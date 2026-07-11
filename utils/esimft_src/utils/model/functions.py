from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from utils.config_file import config
from utils.esimft_src.gear_train_simulator.simulator import Simulator
from utils.esimft_src.utils.data_handle import DataHandler
from utils.esimft_src.utils.gearformer.helper import (
    is_grammatically_correct,
    is_physically_feasible,
)
from utils.esimft_src.utils.processing import SuppressPrint


def compute_logprobs(logits, target):

    log_probs = F.log_softmax(logits, dim=-1)

    selected_log_probs = torch.gather(
        input=log_probs, dim=-1, index=target.unsqueeze(-1)
    ).squeeze(-1)

    return selected_log_probs


def compute_cross_entropy_loss(logits, target, ignore_index):

    loss = torch.nn.functional.cross_entropy(
        rearrange(logits, "b n c -> b c n"),
        target,
        ignore_index=ignore_index,
        reduction="none",
    )
    loss = loss.mean(-1).mean()

    return loss


class GearFormerReward:
    def __init__(self, config):
        self.config = config
        self.simulator = Simulator()

    def calculate_volume(self, min_corner, max_corner):
        # Unpack the corners
        min_x, min_y, min_z = min_corner
        max_x, max_y, max_z = max_corner

        # Calculate the dimensions
        length = max_x - min_x
        width = max_y - min_y
        height = max_z - min_z

        # Compute the volume
        return length, width, height

    def run_simulator(self, input_data):

        seq = input_data["gear_train_sequence"]

        if not is_grammatically_correct(self.config, seq):
            rew = -1
        elif not is_physically_feasible(seq, self.config.catalogue_path):
            rew = -1
        else:
            try:
                with SuppressPrint():
                    res = self.simulator.run(input_data)

                target_obj = input_data["target_obj"]

                if self.config.req_name == "bb":
                    actual_obj = np.array(self.calculate_volume(
                        res["bounding_box_min"], res["bounding_box_max"]
                    ))
                    diff = actual_obj - target_obj
                    violation = np.maximum(diff, 0.0)
                    v = float(np.linalg.norm(violation, ord=2))

                    if v <= 0:
                        rew = 1
                    else:
                        rew = 1 - (2 * v) / (1 + v)

                elif self.config.req_name == "price":
                    actual_obj = res["price"]

                    if actual_obj <= target_obj:
                        rew = 1
                    else:
                        x = actual_obj - target_obj
                        rew = 1 - (2 * x) / (1 + x)

                else:       # original reqs
                    target_obj = input_data["target_obj"]
    
                    if actual_obj <= target_obj:
                        rew = 1
                    else:
                        x = actual_obj - target_obj
                        rew = 1 - (2 * x) / (1 + x)

            except Exception as e:
                rew = -1

        return rew

    def gearformer_sim_rews(self, inputs, labels):

        data_handler = DataHandler(self.config)

        target_values = inputs[1]

        num_threads = 32
        sim_inputs = []

        for i in range(0, len(labels)):
            seq_i = labels[i].long().tolist()

            if 51 in seq_i:
                seq_i = seq_i[: seq_i.index(51) + 1]
            else:
                seq_i[-1] = 51

            seq = []
            for j in range(0, len(seq_i)):
                seq.append(data_handler.inx2name(seq_i[j]))

            # print("target values:", target_values)
            # print("target values i:", target_values[i])
            # print("end thingie:", target_values[i].tolist())
            sim_inputs.append(
                {
                    "id": i,
                    "gear_train_sequence": seq,
                    "target_obj": target_values[i].tolist(),
                }
            )

        with (
            ThreadPoolExecutor(max_workers=self.config.num_threads_sim) as executor,
            SuppressPrint(),
        ):
            results = list(executor.map(self.run_simulator, sim_inputs))

        rews = torch.tensor(results, dtype=torch.float32).to(labels.device)

        return rews

