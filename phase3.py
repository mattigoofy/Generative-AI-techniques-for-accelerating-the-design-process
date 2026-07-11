import copy
import json
import os
import pickle
import random
from typing import List

import numpy as np
import torch
import utils.esimft as esimft_utils
from utils.config_file import config
from utils.esimft import (
    prepare_inputs_and_prompts,
    prepare_req,
    translate_output,
)
from utils.esimft_src.utils.data_handle import DataHandler
from utils.esimft_src.utils.gearformer.sim import run_simulator
from utils.esimft_src.utils.model.gearformer import GFModel, ObjEncoder
from utils.esimft_src.utils.model.gearformer_simft import GearFormerSimFT


from phase import Phase


class Phase3Implementation(Phase):
    MODELS: dict = {
        "pos": {"checkpoint": "sft_pos.dict", "mode": "original_req"},
        "speed": {"checkpoint": "sft_speed.dict", "mode": "original_req"},
        "bb": {"checkpoint": "sft_bb.dict", "mode": "new_req"},
        "price": {"checkpoint": "sft_price.dict", "mode": "new_req"},
    }

    OPTIMIZATION_TO_PROBLEM_KEY: dict = {
        "pos": "output_position",
        "speed": "output_motion_speed",
        "bb": "bb",
        "price": "price",
    }

    MOTION_TYPES = ["R", "T"]
    MOTION_VECTORS = [
        [ 1, 0, 0], [-1, 0, 0],
        [ 0, 1, 0], [ 0,-1, 0],
        [ 0, 0, 1], [ 0, 0,-1],
    ]

    AMOUNT_OF_SIMULATIONS = 30

    def _get_random_input(self) -> dict:
        """
        Returns a randomly generated input
        """
        return {
            "input_motion_type": random.choice(self.MOTION_TYPES),
            "output_motion_type": random.choice(self.MOTION_TYPES),
            "output_motion_speed": random.uniform(0.0002, 11000),
            "output_position": [random.uniform(-1.1, 1.1) for i in range(3)],
            "output_motion_vector": random.choice(self.MOTION_VECTORS),
            "bb": [random.uniform(0.03, 1.8) for i in range(3)],
            "price": random.uniform(500.0, 2500.0),
        }

    @staticmethod
    def _compare_step3(pipeline_input: dict, sim_results: dict):
        """
        Comparing the output of this phase (simulation results) to the expected output (input of the pipeline)
        """
        from utils.esimft_src.utils.gearformer.sim import calculate_volume

        test = {
            "failed_count": 0,
            "input_motion_type_errors": 0,
            "output_motion_type_errors": 0,
            "output_motion_speed_errors": [],
            "output_position_errors": [],
            "output_motion_vector_errors": 0,
            "bb_errors": [],
            "price_errors": [],
            "weight": [],
        }

        for sim in sim_results:
            if sim["id"] == "failed":
                test["failed_count"] += 1
                continue

            input_motion_type_error = int(
                pipeline_input["input_motion_type"] == sim["input_motion_type"]
            )
            test["input_motion_type_errors"] += input_motion_type_error

            output_motion_type_error = int(
                pipeline_input["output_motion_type"] == sim["output_motion_type"]
            )
            test["output_motion_type_errors"] += output_motion_type_error

            required_speed: np.ndarray = np.array(pipeline_input["output_motion_speed"])
            actual_speed: np.ndarray = np.array(sim["output_motion_speed"])
            speed_error: float = np.sqrt((required_speed - actual_speed) ** 2)  # RMS
            test["output_motion_speed_errors"].append(speed_error)

            required_pos: np.ndarray = np.array(pipeline_input["output_position"])
            actual_pos: np.ndarray = np.array(sim["output_position"])
            pos_error: float = np.linalg.norm(required_pos - actual_pos)
            test["output_position_errors"].append(pos_error)

            output_motion_vector_error = int(
                pipeline_input["output_motion_vector"] == sim["output_motion_vector"]
            )
            test["output_motion_vector_errors"] += output_motion_vector_error

            simulation_bb = calculate_volume(sim["bounding_box_min"], sim["bounding_box_max"])
            bb_error: np.ndarray = np.sqrt(
                (np.array(pipeline_input["bb"]) - np.array(simulation_bb )) ** 2
            )
            test["bb_errors"].append(bb_error)
            price_error = np.sqrt(
                (np.array(pipeline_input["price"]) - np.array(sim["price"])) ** 2
            )
            test["price_errors"].append(price_error)

            test["weight"].append(sim["weight"])

        nr_correct_results = len(sim_results) - test["failed_count"]
        if nr_correct_results != 0:
            return {
                "Feasibility": int((1 - test["failed_count"]/len(sim_results)) * 100),
                "Pos error": np.average(test["output_position_errors"]),
                "Speed error": np.average(test["output_motion_speed_errors"]),
                "Motion vector": int(test["output_motion_vector_errors"] / nr_correct_results * 100),
                "In-motion": int(test["input_motion_type_errors"] / nr_correct_results  * 100),
                "Out-motion": int(test["output_motion_type_errors"] / nr_correct_results * 100),
                "Bb error": np.average(test["bb_errors"]),
                "Price error": np.average(test["price_errors"]),
                "Weight": np.average(test["weight"])
                }
        else:
            return {
                "Feasibility": int((1 - test["failed_count"]/len(sim_results)) * 100),
                }


    def run(self) -> None:
        """
        Running phase 3
        """
        print("Running Phase 3: Generating Geartrains")

        # Load problem definition
        problem: dict = self.pipeline_data["problem"]

        optimizations: List[str] = sorted(problem["optimize"])
        scenario: str = "_".join(optimizations)
        num_tests: int = 1

        # Initialize config and device
        data_handler = DataHandler(self.config)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        esimft_utils.config = self.config

        # PREPARE REQS
        #################
        # Generate Pareto requirements
        orig_req = Phase3Implementation.problem_to_orig_req(problem)[0]
        new_reqs = [problem["price"], problem["bb"]]
        data: List = [orig_req + new_reqs]
        req_inputs = prepare_req(data, self.config.pareto_num_samples)

        with open(os.path.join(self.config.pipeline_path, "phase3_req_inputs.pkl"), "wb") as f:
            pickle.dump(req_inputs, f)
        self.pipeline_data["req_inputs"] = req_inputs

        # LOAD MODELS
        ###############
        # Load base GearFormer model
        encoder_path = torch.load(
            os.path.join(self.config.checkpoint_path, self.config.gearformer_encoder_checkpoint_name),
            map_location=device,
        )
        decoder_path = torch.load(
            os.path.join(self.config.checkpoint_path, self.config.gearformer_decoder_checkpoint_name),
            map_location=device,
        )
        gfm = GFModel(self.config, device)

        encoder = gfm.encoder
        decoder = gfm.decoder

        # Load specialized SFT models
        sft_models: dict = {}
        for o in optimizations:
            model_info = self.MODELS[o]

            if model_info["mode"] == "original_req":
                sft_model = GearFormerSimFT(
                    self.config, encoder=encoder, decoder=decoder, device=device
                )
            else:
                if o == "bb":
                    new_req_encoder = ObjEncoder(input_size=3, output_size=self.config.dim).to(
                        device
                    )
                else:
                    new_req_encoder = ObjEncoder(input_size=1, output_size=self.config.dim).to(
                        device
                    )
                sft_model = GearFormerSimFT(
                    self.config,
                    encoder=encoder,
                    decoder=decoder,
                    new_req_encoder=new_req_encoder,
                    device=device,
                )

            sft_model.load_state_dict(
                torch.load(
                    os.path.join(self.config.checkpoint_path, model_info["checkpoint"]),
                    map_location=device,
                )
            )
            sft_models[o] = sft_model

        # GENERATION
        ###############
        # Generate geartrains for each optimization
        all_sequence: List = []
        for o in optimizations:
            reqs = req_inputs[scenario][o + "_eps"][:num_tests]
            r: np.array = np.array(reqs[0])
            r_orig = r[:, :8]

            # Extract new requirements based on optimization type
            if o in ["pos", "speed"]:
                r_new = None
            elif o == "price":
                r_new = r[:, 8:9]
            elif o == "bb":
                r_new = r[:, 9:12]

            inputs, prompts = prepare_inputs_and_prompts(r_orig, r_new, device=device)
            outputs = sft_models[o].generate(inputs, prompts)
            sequence = translate_output(outputs, data_handler)
            all_sequence.extend(sequence)

        with open(self.config.pipeline_geartrains_file, "w") as f:
            json.dump(all_sequence, f)

        self.pipeline_data["geartrains"] = all_sequence
        print("Phase 3 Complete. Geartrains generated.")

    def _load_models_for_test(self, encoder, decoder, device):
        """First loop: load all models and return dict with result lists."""
        loaded = {
            "gearformer": {
                "checkpoint": "",
                "mode": "original_req",
                "Feasibility": [], "In-motion": [], "Out-motion": [],
                "Speed error": [], "Pos error": [], "Motion vector": [],
                "Bb error": [], "Price error": [], "Weight": [],
            },
            "esimft_pos": {
                "checkpoint": "sft_pos.dict",
                "mode": "original_req",
                "Feasibility": [], "In-motion": [], "Out-motion": [],
                "Speed error": [], "Pos error": [], "Motion vector": [],
                "Bb error": [], "Price error": [], "Weight": [],
            },
            # "esimft_speed": {
            #     "checkpoint": "sft_speed.dict",
            #     "mode": "original_req",
            #     "Feasibility": [], "In-motion": [], "Out-motion": [],
            #     "Speed error": [], "Pos error": [], "Motion vector": [],
            #     "Bb error": [], "Price error": [], "Weight": [],
            # },
            "esimft_bb": {
                "checkpoint": "sft_bb.dict",
                "mode": "new_req",
                "Feasibility": [], "In-motion": [], "Out-motion": [],
                "Speed error": [], "Pos error": [], "Motion vector": [],
                "Bb error": [], "Price error": [], "Weight": [],
            },
            "esimft_price": {
                "checkpoint": "sft_price.dict",
                "mode": "new_req",
                "Feasibility": [], "In-motion": [], "Out-motion": [],
                "Speed error": [], "Pos error": [], "Motion vector": [],
                "Bb error": [], "Price error": [], "Weight": [],
            },
            # "ppo_bb": {
            #     "checkpoint": "ppo_bb/epoch_19.dict",
            #     "mode": "new_req",
            #     "Feasibility": [], "In-motion": [], "Out-motion": [],
            #     "Speed error": [], "Pos error": [], "Motion vector": [],
            #     "Bb error": [], "Price error": [], "Weight": [],
            # },
            # "ppo_price": {
            #     "checkpoint": "ppo_price/epoch_19.dict",
            #     "mode": "new_req",
            #     "Feasibility": [], "In-motion": [], "Out-motion": [],
            #     "Speed error": [], "Pos error": [], "Motion vector": [],
            #     "Bb error": [], "Price error": [], "Weight": [],
            # },
            # "dpo_bb": {
            #     "checkpoint": "dpo_bb/epoch_19.dict",
            #     "mode": "new_req",
            #     "Feasibility": [], "In-motion": [], "Out-motion": [],
            #     "Speed error": [], "Pos error": [], "Motion vector": [],
            #     "Bb error": [], "Price error": [], "Weight": [],
            # },
            # "dpo_price": {
            #     "checkpoint": "dpo_price/epoch_19.dict",
            #     "mode": "new_req",
            #     "Feasibility": [], "In-motion": [], "Out-motion": [],
            #     "Speed error": [], "Pos error": [], "Motion vector": [],
            #     "Bb error": [], "Price error": [], "Weight": [],
            # },
        }

        for model_name, model_data in loaded.items():
            enc = copy.deepcopy(encoder)
            dec = copy.deepcopy(decoder)

            if model_data["mode"] == "original_req":
                sft_model = GearFormerSimFT(self.config, encoder=enc, decoder=dec, device=device)
            else:
                if "bb" in model_name:
                    new_req_encoder = ObjEncoder(input_size=3, output_size=self.config.dim).to(device)
                else:
                    new_req_encoder = ObjEncoder(input_size=1, output_size=self.config.dim).to(device)
                sft_model = GearFormerSimFT(self.config, encoder=enc, decoder=dec, new_req_encoder=new_req_encoder, device=device)

            if model_data["checkpoint"]:
                print(os.path.join(self.config.checkpoint_path, model_data["checkpoint"]))
                sft_model.load_state_dict(
                    torch.load(
                        os.path.join(self.config.checkpoint_path, model_data["checkpoint"]),
                        map_location=device,
                    )
                )

            model_data["sft_model"] = sft_model

        return loaded

    def test(self) -> None:
        """
        Test phase 3 
        """

        print("Testing Phase 3: Geartrain Creation")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data_handler = DataHandler(self.config)
        gfm = GFModel(self.config, device)
        encoder = gfm.encoder
        decoder = gfm.decoder

        # First loop: load all models
        models = self._load_models_for_test(encoder, decoder, device)

        # Second loop: for each simulation, generate ONE random input and test ALL models on it
        for i in range(self.AMOUNT_OF_SIMULATIONS):
            inp = self._get_random_input()
            orig_req = Phase3Implementation.problem_to_orig_req(inp)

            for model_name, model_data in models.items():
                if "price" in model_name:
                    new_req = [[inp["price"]]]
                elif "bb" in model_name:
                    new_req = [inp["bb"]]
                else:
                    new_req = None

                inputs, prompts = prepare_inputs_and_prompts(orig_req, new_req, device=device)
                pred_batch = model_data["sft_model"].generate(inputs, prompts)
                sequence = translate_output(pred_batch, data_handler)
                sequence = sequence[0]

                input_data = {"gear_train_sequence": sequence, "id": 0}
                result = run_simulator(self.config, input_data)

                compare_results = self._compare_step3(inp, [result])
                for key in compare_results.keys():
                    model_data[key].append(compare_results[key])

        import csv

        output_csv = [
            ["Model", "Feasibility", "Pos error", "Speed error", "Motion vector",
             "In-motion", "Out-motion", "Bb error", "Price error", "Weight"]
        ]

        for model_name, model_data in models.items():
            current_row = [model_name.title().replace("_", " ")]
            for key in output_csv[0]:
                if key == "Model":
                    continue
                avg = np.average(model_data[key])
                if key in ("Feasibility", "Motion vector", "In-motion", "Out-motion"):
                    current_row.append(f"{avg:.0f} %")
                else:
                    current_row.append(f"{avg:.2f}")
            output_csv.append(current_row)

        with open(os.path.join(self.config.test_path, "phase3.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(output_csv)

        print(f"Phase 3 Test Complete. Results saved to {os.path.join(self.config.test_path, "phase3.csv")}")

    def test_dpo_ppo(self, req: str = "price") -> None:
        """
        This function checks if the LR has influence on the DPO models
        """
        print(f"Running DPO/PPO check for req={req}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data_handler = DataHandler(self.config)

        AMOUNT_OF_SIMULATIONS = 30

        def generate_random_inputs(amount):
            output = []
            for _ in range(amount):
                output.append(self._get_random_input())
            return output

        testing_inputs = generate_random_inputs(AMOUNT_OF_SIMULATIONS)

        table = [["LR"]]
        for i in range(20):
            table[0].append(f"epoch {i}")

        for lr in [0.001, 0.0001, 0.00001, 0.000001]:
            print(f"lr: {lr}")

            path_checkpoint = f"sft_{req}.dict"
            path_train_pref = f"trainings_data/esimft_data/pref_{req}_train.pkl"
            path_val_pref = f"trainings_data/esimft_data/pref_{req}_val.pkl"
            dpo_folder = f"dpo_{req}"

            from utils.train_scripts.train import train_dpo
            train_dpo(
                data_pref_train=path_train_pref,
                data_pref_val=path_val_pref,
                req=req,
                epoch=20,
                sft_model_checkpoint_name=path_checkpoint,
                dpo_model_checkpoint_folder=dpo_folder,
                lr=lr,
            )

            row = [lr]

            for i in range(20):
                gfm = GFModel(self.config, device)
                encoder = copy.deepcopy(gfm.encoder)
                decoder = copy.deepcopy(gfm.decoder)

                if "bb" in req:
                    new_req_encoder = ObjEncoder(input_size=3, output_size=self.config.dim).to(device)
                else:
                    new_req_encoder = ObjEncoder(input_size=1, output_size=self.config.dim).to(device)

                model = GearFormerSimFT(
                    self.config,
                    encoder=encoder,
                    decoder=decoder,
                    new_req_encoder=new_req_encoder,
                    device=device,
                )
                model.load_state_dict(
                    torch.load(
                        os.path.join(self.config.checkpoint_path, dpo_folder, f"epoch_{i}.dict"),
                        map_location=device,
                    )
                )

                feasibilities = []
                for inp in testing_inputs:
                    orig_req = Phase3Implementation.problem_to_orig_req(inp)
                    if "price" in req:
                        new_req = [[inp["price"]]]
                    elif "bb" in req:
                        new_req = [inp["bb"]]
                    else:
                        new_req = None

                    inputs, prompts = prepare_inputs_and_prompts(orig_req, new_req, device=device)
                    pred_batch = model.generate(inputs, prompts)
                    sequence = translate_output(pred_batch, data_handler)
                    sequence = sequence[0]

                    input_data = {"gear_train_sequence": sequence, "id": 0}
                    result = run_simulator(self.config, input_data)

                    compare_results = self._compare_step3(inp, [result])
                    feasibilities.append(compare_results["Feasibility"])

                row.append(np.average(feasibilities))

            table.append(row)

        with open(os.path.join(self.config.test_path, "phase3_dpo_check.csv"), "w", newline="") as f:
            import csv
            writer = csv.writer(f)
            writer.writerows(table)

        print("DPO/PPO check complete. Results saved to output/dpo_ppo_check.csv")

    @staticmethod
    def problem_to_orig_req(problem: dict) -> list[list]:
        """Convert problem dict to orig_req format for GearFormer."""

        def parse_motion_vector(motion_vector: list[float]) -> tuple[int, int]:
            for i in range(3):
                if motion_vector[i] > 0.5:
                    return i, 1
                elif motion_vector[i] < -0.5:
                    return i, -1
            return 0, 1

        input_motion_type = 0 if problem["input_motion_type"] == "R" else 1
        output_motion_type = 0 if problem["output_motion_type"] == "R" else 1
        speed_ratio = problem["output_motion_speed"]
        pos_x, pos_y, pos_z = problem["output_position"]
        output_motion_direction, output_motion_sign = parse_motion_vector(
            problem["output_motion_vector"]
        )

        return [
            [
                np.int64(input_motion_type),
                np.int64(output_motion_type),
                np.float64(speed_ratio),
                np.float64(pos_x),
                np.float64(pos_y),
                np.float64(pos_z),
                np.int64(output_motion_direction),
                np.int64(output_motion_sign),
            ]
        ]

    @staticmethod
    def cleanup_dpo_csv(input_file: str = "phase3_dpo_check.csv", output_file: str = "phase3_dpo_check_cleaned.csv") -> None:
        """
        Function to cleanup the DPO csv from `test_dpo_ppo`-function for the text
        """
        import csv

        with open(os.path.join(self.config.test_path, input_file), newline="") as f:
            rows = list(csv.reader(f))

        rounded = []
        for idx_row, row in enumerate(rows):
            new_row = []
            for idx_cell, cell in enumerate(row):
                if idx_row == 0 or idx_cell == 0:
                    new_row.append(cell)
                else:
                    new_row.append(str(round(float(cell), 1)))
            rounded.append(new_row)

        transposed = list(zip(*rounded))

        with open(os.path.join(self.config.test_path, output_file), "w", newline="") as f:
            csv.writer(f).writerows(transposed)

        print(f"Cleaned '{input_file}' -> '{output_file}'")


if __name__ == "__main__":
    config = config()

    with open(config.pipeline_requirements_file) as f:
        problem: dict = json.load(f)

    phase = Phase3Implementation(config, {"problem": problem})
    if not config.run_test:
        phase.run()
    else:
        phase.test()


