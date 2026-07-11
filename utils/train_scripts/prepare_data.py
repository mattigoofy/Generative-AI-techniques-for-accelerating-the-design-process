import os

import numpy as np
import pandas as pd
import torch
from utils.config_file import config

torch.manual_seed(0)
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat

from utils.esimft_src.utils.gearformer.sim import calculate_volume, run_simulator
from utils.esimft_src.utils.model.gearformer import GFModel
from utils.esimft_src.utils.processing import SuppressPrint

config = config()


def esimft():
    # Load and concatenate all CSVs
    dataframes = []
    csv_files = [config.gearformer_val_data, config.gearformer_test_data]
    for csv_path in csv_files:
        print(f"Loading {csv_path} ...")
        df = pd.read_csv(csv_path, header=None)
        dataframes.append(df)

    data = pd.concat(dataframes, ignore_index=True)
    data_size = len(data.index)
    print(f"Total concatenated rows: {data_size}")

    # Shuffle data
    shuffled_data = data.sample(frac=1).reset_index(drop=True)

    # Compute split indices
    test_size = int(data_size * config.simft_test_ratio)
    simft_test_idx = test_size // 2
    pareto_test_idx = test_size
    esimft_split_idx = int(test_size * 2 + (data_size - test_size * 2) / 2)

    simft_test = shuffled_data[:simft_test_idx]
    pareto_test = shuffled_data[simft_test_idx:pareto_test_idx]
    esimft_1 = shuffled_data[pareto_test_idx:esimft_split_idx]
    esimft_2 = shuffled_data[esimft_split_idx:]

    print("\nSplit sizes:")
    print(f"  eSimFT data split 1 size:    {len(esimft_1)} rows")
    print(f"  eSimFT data split 2 size:   {len(esimft_2)} rows")
    print(f"  SimFT test size:   {len(simft_test)} rows")
    print(f"  Pareto test size:  {len(pareto_test)} rows")
    print(
        f"  Total check:       {len(simft_test) + len(pareto_test) + len(esimft_1) + len(esimft_2)} rows"
    )

    print("\nStoring pickle files")
    esimft_1.to_pickle(config.data_esimft_1)
    esimft_2.to_pickle(config.data_esimft_2)
    simft_test.to_pickle(config.data_simft_test)
    pareto_test.to_pickle(config.data_pareto_test)

    print("Saved files:")
    print(f"  eSimFT split 1   -> {config.data_esimft_1}")
    print(f"  eSimFT split 2  -> {config.data_esimft_2}")
    print(f"  SimFT test  -> {config.data_simft_test}")
    print(f"  Pareto test -> {config.data_pareto_test}")


def original_req(
    req_name: str, sample_size: int, data_sft_train: str, data_sft_val: str
):
    torch.manual_seed(0)
    print(type(config))
    print(config)
    import inspect

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(inspect.getfile(GFModel))
    print(inspect.getfile(run_simulator))

    gfm = GFModel(config, device=device)
    gfm.encoder.eval()
    gfm.decoder.eval()

    if config.sft_mode == "original_req" or config.sft_mode == "ric":
        # use both data for sft and pref finetuning
        data1 = pd.read_pickle(config.data_esimft_1)
        data2 = pd.read_pickle(config.data_esimft_2)
        data = pd.concat([data1, data2], ignore_index=True)
    else:
        data = pd.read_pickle(config.data_esimft_1)

    data_size = len(data.index)

    print("generating data...")
    dataset = []

    for i in range(0, data_size):
        print(i, " out of ", data_size)

        row = data.iloc[i]
        req_input = []

        for k in range(
            config.gf_data_req_input_start_idx, config.gf_data_req_input_end_idx + 1
        ):
            req_input.append(row.iloc[k])

        if req_name == "speed":
            target_speed = row.iloc[config.gf_data_req_speed_idx]
        elif req_name == "pos":
            target_pos = [
                row.iloc[config.gf_data_req_pos_idx[0]],
                row.iloc[config.gf_data_req_pos_idx[1]],
                row.iloc[config.gf_data_req_pos_idx[2]],
            ]
        else:
            print("Requirement name not supported")
            exit()

        req_input_batch = []
        for j in range(0, sample_size):
            req_input_batch.append(req_input)

        seq_idx_batch, seq_batch = gfm.run(req_input_batch)

        for j in range(0, sample_size):
            input_data = {"gear_train_sequence": seq_batch[j], "id": 0}
            print("input data", input_data)

            # with SuppressPrint():
            sim_results = run_simulator(config, input_data)

            if sim_results["id"] == "failed":
                print(f"  Sample {j} FAILED simulation")
                print(f"  sim_results: {sim_results}")
                continue

            new_speed = sim_results["output_motion_speed"]
            new_position = sim_results["output_position"]
            print(f"  Sample {j}: speed={new_speed}, pos={new_position}")

            if req_name == "speed":
                print(
                    f"  target_speed={target_speed}, close={np.isclose(new_speed, target_speed, rtol=1e-6)}"
                )
                if np.isclose(new_speed, target_speed, rtol=1e-6):
                    dataset.append((req_input, seq_idx_batch[j]))
                    break
            elif req_name == "pos":
                dist = np.linalg.norm((np.array(new_position) - np.array(target_pos)))
                print(f"  target_pos={target_pos}, dist={dist}")
                if (
                    np.linalg.norm((np.array(new_position) - np.array(target_pos)))
                    < 2e-02
                ):
                    dataset.append((req_input, seq_idx_batch[j]))
                    break

    val_size = int(len(dataset) * config.sft_val_ratio)
    train_dataset = dataset[val_size:]
    val_dataset = dataset[:val_size]

    print()
    print("storing files...")

    df = pd.DataFrame(train_dataset, columns=["req_input", "chosen_seq"])
    df.to_pickle(data_sft_train)
    df = pd.DataFrame(val_dataset, columns=["req_input", "chosen_seq"])
    df.to_pickle(data_sft_val)

    print(f"SFT data for {req_name} saved at: {data_sft_train} and {data_sft_val}")


def new_req(req_name: str, sample_size: int, data_sft_train: str, data_sft_val: str):
    torch.manual_seed(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gfm = GFModel(config, device)
    gfm.encoder.eval()
    gfm.decoder.eval()

    # use both data for sft and pref finetuning
    data = pd.read_pickle(config.data_esimft_1)

    data_size = len(data.index)

    print("generating data...")
    dataset = []

    for i in range(0, data_size):
        print(i, " out of ", data_size)
        row = data.iloc[i]
        req_input_batch = []

        for j in range(0, sample_size):
            req_input = []
            for k in range(
                config.gf_data_req_input_start_idx, config.gf_data_req_input_end_idx + 1
            ):
                req_input.append(row.iloc[k])
            req_input_batch.append(req_input)

        seq_idx_batch, seq_batch = gfm.run(req_input_batch)

        for j in range(0, sample_size):
            input_data = {"gear_train_sequence": seq_batch[j], "id": 0}

            with SuppressPrint():
                sim_results = run_simulator(config, input_data)

            if sim_results["id"] == "failed":
                continue

            if req_name == "price":
                price = sim_results["price"]
                price_var = np.random.uniform(0, 0.5)
                obj_input = [price * (1 + price_var)]

            elif req_name == "bb":
                bb_min = sim_results["bounding_box_min"]
                bb_max = sim_results["bounding_box_max"]
                bb_vol = np.array(calculate_volume(bb_min, bb_max))
                bb_vol_var = np.random.uniform(0, 0.5, size=3)
                obj_input = bb_vol * (1 + bb_vol_var)

            dataset.append((req_input, seq_idx_batch[j], obj_input))

    val_size = int(len(dataset) * config.sft_val_ratio)
    train_dataset = dataset[val_size:]
    val_dataset = dataset[:val_size]

    print()
    print("storing files...")

    df = pd.DataFrame(
        train_dataset, columns=["req_input", "chosen_seq", "new_req_value"]
    )
    df.to_pickle(data_sft_train)
    df = pd.DataFrame(val_dataset, columns=["req_input", "chosen_seq", "new_req_value"])
    df.to_pickle(data_sft_val)

    print(f"SFT data for {req_name} saved at: {data_sft_train} and {data_sft_val}")


def pref_data(
    req_name: str, sample_size: int, data_pref_train: str, data_pref_val: str
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gfm = GFModel(config, device)
    gfm.encoder.eval()
    gfm.decoder.eval()

    data = pd.read_pickle(config.data_esimft_2)

    data_size = len(data.index)

    print("generating data...")
    dataset = []

    for i in range(0, data_size):
        print(i, " out of ", data_size)
        row = data.iloc[i]

        req_input_batch = []
        for j in range(0, sample_size):
            req_input = []
            for k in range(
                config.gf_data_req_input_start_idx, config.gf_data_req_input_end_idx + 1
            ):
                req_input.append(row.iloc[k])
            req_input_batch.append(req_input)

        seq_idx_batch, seq_batch = gfm.run(req_input_batch)

        sim_input_b = []
        for j in range(0, sample_size):
            sim_input_b.append({"id": j, "gear_train_sequence": seq_batch[j]})

        with (
            ThreadPoolExecutor(max_workers=config.num_threads_sim) as executor,
            SuppressPrint(),
        ):
            results = list(executor.map(run_simulator, repeat(config), sim_input_b))

        best_price_idx = -1
        best_bb_vol_idx = -1
        worst_price_idx = -1
        worst_bb_vol_idx = -1
        best_price = 1e9
        worst_price = 0
        best_bb_vol = 1e9
        worst_bb_vol = 0

        best_sol_idx = -1
        worst_sol_idx = -1
        best_value = 1e9
        worst_value = 0

        for i in range(0, len(results)):
            if results[i]["id"] == "failed":
                continue

            if req_name == "price":
                value = results[i]["price"]
            elif req_name == "bb":
                value = calculate_volume(
                    results[i]["bounding_box_min"], results[i]["bounding_box_max"]
                )

            if np.prod(value) < np.prod(best_value):        # if bb (3 values) tak product
                best_value = value
                best_sol_idx = i
            if np.prod(value) > np.prod(worst_value):
                worst_value = value
                worst_sol_idx = i

        mid_value = np.mean([best_value, worst_value], axis=0)

        dataset.append(
            (
                req_input,
                seq_idx_batch[best_sol_idx],
                seq_idx_batch[worst_sol_idx],
                mid_value,
            )
        )

    val_size = int(len(dataset) * config.pref_val_ratio)
    val_dataset = dataset[:val_size]
    train_dataset = dataset[val_size:]

    print()
    print("storing files...")

    df = pd.DataFrame(
        train_dataset, columns=["req_input", "chosen_seq", "reject_seq", "mid_val"]
    )
    df.to_pickle(data_pref_train)
    df = pd.DataFrame(
        val_dataset, columns=["req_input", "chosen_seq", "reject_seq", "mid_val"]
    )
    df.to_pickle(data_pref_val)

    print(
        f"Preference data for new requirement, {req_name}, saved at: {data_pref_train} and {data_pref_val}"
    )

