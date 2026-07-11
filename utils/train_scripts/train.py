import torch

torch.manual_seed(0)
import os

import numpy as np
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from utils.config_file import config
from utils.esimft_src.utils.data_handle import DataHandler
from utils.esimft_src.utils.model.dpo import DPO
from utils.esimft_src.utils.model.functions import GearFormerReward
from utils.esimft_src.utils.model.gearformer import GFModel, ObjEncoder, WeightEncoder
from utils.esimft_src.utils.model.gearformer_simft import GearFormerSimFT
from utils.esimft_src.utils.model.ppo import PPO
from utils.esimft_src.utils.model.sft import SFT

config = config()


def train_sft(
    sft_mode: str,
    req: str,
    epoch: int,
    data_sft_train: str,
    data_sft_val: str,
    sft_model_checkpoint_name: str,
):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config.train_data_path = data_sft_train
    config.val_data_path = data_sft_val

    data_handler = DataHandler(config)

    gfm = GFModel(
        config,
        device,
        encoder_checkpoint_path=config.gearformer_encoder_checkpoint_name,
        decoder_checkpoint_path=config.gearformer_decoder_checkpoint_name,
    )
    encoder = gfm.encoder
    decoder = gfm.decoder

    if sft_mode == "original_req":
        train_loader = data_handler.get_sft_data(config.BS, if_val=False)
        val_loader = data_handler.get_sft_data(config.BS, if_val=True)

        gfm_ft = GearFormerSimFT(
            config, encoder=encoder, decoder=decoder, device=device
        )

    elif sft_mode == "new_req":
        train_loader = data_handler.get_sft_obj_data(config.BS, if_val=False)
        val_loader = data_handler.get_sft_obj_data(config.BS, if_val=True)

        if req == "bb":
            new_req_encoder = ObjEncoder(input_size=3, output_size=config.dim).to(
                device
            )
        if req == "price":
            new_req_encoder = ObjEncoder(input_size=1, output_size=config.dim).to(
                device
            )

        gfm_ft = GearFormerSimFT(
            config,
            encoder=encoder,
            decoder=decoder,
            new_req_encoder=new_req_encoder,
            freeze_new_req_encoder=False,
            device=device,
        )

    elif sft_mode == "ric":
        train_loader = data_handler.get_sft_ric_data(config.BS, if_val=False)
        val_loader = data_handler.get_sft_ric_data(config.BS, if_val=True)

        new_req_encoder = ObjEncoder(input_size=2, output_size=config.dim).to(device)
        weight_encoder = WeightEncoder(input_size=4, output_size=config.dim).to(device)

        gfm_ft = GearFormerSimFT(
            config,
            encoder=encoder,
            decoder=decoder,
            new_req_encoder=new_req_encoder,
            weight_encoder=weight_encoder,
            freeze_new_req_encoder=False,
            freeze_weight_encoder=False,
            ric=True,
            device=device,
        )

    sft = SFT(gfm_ft)

    prev_val_loss = 1e6
    prev_model_state = None

    for epoch in range(epoch):
        total_loss_val, val_len = 0, 0
        total_loss_train, train_len = 0, 0

        # train
        for batch_idx, (batch_data) in enumerate(tqdm(train_loader)):
            loss = sft.training_step(
                inputs=batch_data["inputs"], labels=batch_data["seq"]
            )

            total_loss_train += loss * len(batch_data["seq"])
            train_len += len(batch_data["seq"])

        # validation
        for batch_idx, (batch_data) in enumerate(tqdm(val_loader)):
            loss = sft.validation_step(
                inputs=batch_data["inputs"], labels=batch_data["seq"]
            )

            total_loss_val += loss * len(batch_data["seq"])
            val_len += len(batch_data["seq"])

        print(
            f"Epoch: {epoch}, Train loss: {total_loss_train / train_len}, Val loss: {total_loss_val / val_len}"
        )

        # stop when val loss stops improving and save only the best checkpoint
        if total_loss_val < prev_val_loss:
            prev_model_state = gfm_ft.state_dict()
            prev_val_loss = total_loss_val
        else:
            print("Validation loss stopped improving...")

            model_save_path = os.path.join(
                config.checkpoint_path, sft_model_checkpoint_name
            )
            torch.save(prev_model_state, model_save_path)

            print(f"Best checkpoints saved at {model_save_path}")


def train_dpo(
    data_pref_train: str,
    data_pref_val: str,
    req: str,
    epoch: int,
    sft_model_checkpoint_name: str,
    dpo_model_checkpoint_folder: str,
    lr: float = config.lr
):
    config.lr = lr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config.train_data_path = data_pref_train
    config.val_data_path = data_pref_val

    data_handler = DataHandler(config)

    train_loader = data_handler.get_pref_obj_data(config.BS, if_val=False)
    val_loader = data_handler.get_pref_obj_data(config.BS, if_val=True)

    gfm = GFModel(config, device)
    encoder = gfm.encoder
    decoder = gfm.decoder

    if req == "bb":
        new_req_encoder = ObjEncoder(input_size=3, output_size=config.dim).to(device)
    if req == "price":
        new_req_encoder = ObjEncoder(input_size=1, output_size=config.dim).to(device)

    sft_model = GearFormerSimFT(
        config,
        encoder=encoder,
        decoder=decoder,
        new_req_encoder=new_req_encoder,
        device=device,
    )
    sft_model.load_state_dict(
        torch.load(
            os.path.join(config.checkpoint_path, sft_model_checkpoint_name),
            map_location=device,
        )
    )

    dpo = DPO(sft_model, beta=config.dpo_beta)

    prev_val_loss = 1e6
    prev_model_state = None

    for epoch in range(epoch):
        total_loss_val, val_len = 0, 0
        total_loss_train, train_len = 0, 0
        total_preferred_rewards, total_reject_rewards = 0, 0

        for batch_idx, (batch_data) in enumerate(tqdm(train_loader)):
            inputs = batch_data["inputs"]
            preferred_labels = batch_data["chosen_seq"]
            reject_labels = batch_data["rejected_seq"]

            loss, preferred_rewards, rejected_rewards = dpo.training_step(
                inputs, preferred_labels, reject_labels
            )

            total_loss_train += loss * len(batch_data["chosen_seq"])
            train_len += len(batch_data["chosen_seq"])

            total_preferred_rewards += preferred_rewards
            total_reject_rewards += rejected_rewards

        for batch_idx, (batch_data) in enumerate(tqdm(val_loader)):
            inputs = batch_data["inputs"]
            preferred_labels = batch_data["chosen_seq"]
            reject_labels = batch_data["rejected_seq"]

            loss, preferred_rewards, rejected_rewards = dpo.validation_step(
                inputs, preferred_labels, reject_labels
            )

            total_loss_val += loss * len(batch_data["chosen_seq"])
            val_len += len(batch_data["chosen_seq"])

        print(
            f"Epoch: {epoch}, Train loss: {total_loss_train / train_len}, Val loss: {total_loss_val / val_len}"
        )
        print(
            f"Chosen rewards: {total_preferred_rewards / train_len}, Rejected rewards: {total_reject_rewards / train_len}, Diff: {(total_preferred_rewards - total_reject_rewards) / train_len}"
        )
        print()

        # save at every epoch since we need to use the simulation-based eval metric to decide the best model
        checkpoint_folder = os.path.join(
            config.checkpoint_path, dpo_model_checkpoint_folder
        )
        os.makedirs(checkpoint_folder, exist_ok=True)
        torch.save(
            sft_model.state_dict(),
            os.path.join(checkpoint_folder, f"epoch_{epoch}.dict"),
        )


def train_ppo(
    data_pref_train: str,
    data_pref_val: str,
    req: str,
    epoch: int,
    sft_model_checkpoint_name: str,
    ppo_model_checkpoint_folder: str,
    lr: float = config.lr
):
    config.lr = lr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config.train_data_path = data_pref_train
    config.val_data_path = data_pref_val

    data_handler = DataHandler(config)

    train_loader = data_handler.get_pref_obj_data(config.BS, if_val=False)
    val_loader = data_handler.get_pref_obj_data(config.BS, if_val=True)

    gfm = GFModel(config, device)
    encoder = gfm.encoder
    decoder = gfm.decoder

    if req == "bb":
        new_req_encoder = ObjEncoder(input_size=3, output_size=config.dim).to(device)
    if req == "price":
        new_req_encoder = ObjEncoder(input_size=1, output_size=config.dim).to(device)

    sft_model = GearFormerSimFT(
        config,
        encoder=encoder,
        decoder=decoder,
        new_req_encoder=new_req_encoder,
        device=device,
    )
    sft_model.load_state_dict(
        torch.load(
            os.path.join(config.checkpoint_path, sft_model_checkpoint_name),
            map_location=device,
        )
    )

    gfm_rew = GearFormerReward(config)

    ppo = PPO(
        actor=sft_model,
        rews_fn=gfm_rew.gearformer_sim_rews,
        temperature=config.ppo_temperature,
        beta=config.ppo_beta,
        clip=config.ppo_clip,
        mb_size=config.ppo_mb_size,
    )

    prev_val_loss = 1e6
    prev_model_state = None

    for epoch in range(epoch):
        total_loss_train, train_len = 0, 0

        for batch_idx, (batch_data) in enumerate(tqdm(train_loader)):
            inputs = batch_data["inputs"]
            labels = batch_data["chosen_seq"].long().to(device)

            loss = ppo.training_step(inputs, labels)

            total_loss_train += loss * len(labels)
            train_len += len(labels)

        print(f"Epoch: {epoch}, Train loss: {total_loss_train / train_len}")
        print()

        checkpoint_folder = os.path.join(
            config.checkpoint_path, ppo_model_checkpoint_folder
        )
        os.makedirs(checkpoint_folder, exist_ok=True)
        torch.save(
            sft_model.state_dict(),
            os.path.join(checkpoint_folder, f"epoch_{epoch}.dict"),
        )

