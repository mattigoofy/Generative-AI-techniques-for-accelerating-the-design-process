import os

from utils.config_file import config
from utils.train_scripts.prepare_data import esimft, new_req, original_req, pref_data
from utils.train_scripts.train import train_dpo, train_ppo, train_sft

config = config()
print(config.setup_prep_data)

LR = 1e-06

# DATAGEN
##########
if "esimft" in config.setup_prep_data:
    print("esimft")
    esimft()

original_reqs = ["speed", "pos"]

if "original_req" in config.setup_prep_data:
    for req in original_reqs:
        path_train = os.path.join(config.esimft_data, f"sft_{req}_train.pkl")
        path_val = os.path.join(config.esimft_data, f"sft_{req}_val.pkl")
        original_req(
            req_name=req,
            sample_size=100,
            data_sft_train=path_train,
            data_sft_val=path_val,
        )

new_reqs = ["price", "bb"]
# new_reqs = ["bb"]

for req in new_reqs:
    path_train = os.path.join(config.esimft_data, f"sft_{req}_train.pkl")
    path_val = os.path.join(config.esimft_data, f"sft_{req}_val.pkl")

    if "new_req" in config.setup_prep_data:
        new_req(
            req_name=req,
            sample_size=100,
            data_sft_train=path_train,
            data_sft_val=path_val,
        )

    path_train_pref = os.path.join(config.esimft_data, f"pref_{req}_train.pkl")
    path_val_pref = os.path.join(config.esimft_data, f"pref_{req}_val.pkl")

    if "pref_data" in config.setup_prep_data:
        pref_data(
            req_name=req,
            sample_size=100,
            data_pref_train=path_train_pref,
            data_pref_val=path_val_pref,
        )

# TRAIN MODELS
################
if "original_req" in config.setup_train:
    for req in original_reqs:
        path_train = os.path.join(config.esimft_data, f"sft_{req}_train.pkl")
        path_val = os.path.join(config.esimft_data, f"sft_{req}_val.pkl")
        path_checkpoint = f"sft_{req}.dict"
        train_sft(
            sft_mode="original_req",
            req=req,
            epoch=20,
            data_sft_train=path_train,
            data_sft_val=path_val,
            sft_model_checkpoint_name=path_checkpoint,
        )

for req in new_reqs:
    path_train = os.path.join(config.esimft_data, f"sft_{req}_train.pkl")
    path_val = os.path.join(config.esimft_data, f"sft_{req}_val.pkl")
    path_checkpoint = f"sft_{req}.dict"

    if "new_req" in config.setup_train:
        train_sft(
            sft_mode="new_req",
            req = req,
            epoch=20,
            data_sft_train=path_train,
            data_sft_val=path_val,
            sft_model_checkpoint_name=path_checkpoint,
        )

    path_train_pref = os.path.join(config.esimft_data, f"pref_{req}_train.pkl")
    path_val_pref = os.path.join(config.esimft_data, f"pref_{req}_val.pkl")
    dpo_folder = f"dpo_{req}"
    ppo_folder = f"ppo_{req}"

    if "dpo" in config.setup_train:
        train_dpo(
            data_pref_train=path_train_pref,
            data_pref_val=path_val_pref,
            req = req,
            epoch=20,
            sft_model_checkpoint_name=path_checkpoint,
            dpo_model_checkpoint_folder=dpo_folder,
            lr = LR
        )

    if "ppo" in config.setup_train:
        train_ppo(
            data_pref_train=path_train_pref,
            data_pref_val=path_val_pref,
            req = req,
            epoch=20,
            sft_model_checkpoint_name=path_checkpoint,
            ppo_model_checkpoint_folder=ppo_folder,
            lr = LR
        )

