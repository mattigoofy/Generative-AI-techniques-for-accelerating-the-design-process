import json
import os
from typing import List

import numpy as np
import utils.esimft as esimft_utils
from utils.config_file import config
from utils.esimft import (
    eval_solutions,
    find_obj_pairs_compared_to_input,
    find_obj_triples_compared_to_input,
    pareto_frontier,
)
from utils.esimft_src.utils.gearformer.sim import calculate_volume

from phase import Phase


class Phase4Evaluation(Phase):
    @staticmethod
    def _compare_step4(pareto_points):
        pareto_points = np.array(pareto_points)
        for i in range(len(pareto_points)):
            for j in range(len(pareto_points)):
                if np.all(pareto_points[j] <= pareto_points[i]) and np.any(
                    pareto_points[j] < pareto_points[i]
                ):  # Strict domination check
                    if i != j:
                        return {"Pareto front": False}

        return {"Pareto front": True}

    def run(self) -> None:
        print("Running Phase 4: Gear Simulation")

        problem: dict = self.pipeline_data["problem"]
        geartrains: List = self.pipeline_data["geartrains"]
        req_inputs: dict = self.pipeline_data["req_inputs"]

        esimft_utils.config = self.config

        optimizations: List[str] = sorted(problem["optimize"])
        scenario: str = "_".join(optimizations)
        num_tests: int = 1

        sim_results: List = eval_solutions(geartrains)

        obj_set: List = []
        sim_to_obj_set: List = []
        start: int = 0

        for o in optimizations:
            reqs: List = req_inputs[scenario][o + "_eps"][:num_tests]
            r: np.ndarray = np.array(reqs[0])
            n: int = r.shape[0]

            if len(optimizations) == 2:
                obj_sub_set, sim_to_obj = find_obj_pairs_compared_to_input(
                    sim_results[start : start + n], problem, scenario
                )
            elif len(optimizations) == 3:
                obj_sub_set, sim_to_obj = find_obj_triples_compared_to_input(
                    sim_results[start : start + n], problem, scenario
                )

            obj_set += obj_sub_set
            sim_to_obj_set += sim_to_obj
            start += n

        pareto_points: np.ndarray = np.array(pareto_frontier(np.array(obj_set)))
        pareto_points = pareto_points[pareto_points[:, 0].argsort()]

        pareto_designs: List[dict] = []

        for pareto_point in pareto_points:
            for idx, obj_pair in enumerate(obj_set):
                if np.allclose(obj_pair, pareto_point, atol=1e-10):
                    design_info: dict = sim_to_obj_set[idx]
                    design_info["bb"] = calculate_volume(
                        design_info["bounding_box_min"], design_info["bounding_box_max"]
                    )
                    design_info["pareto_point"] = pareto_point.tolist()
                    pareto_designs.append(design_info)
                    break
        
        with open(self.config.pipeline_simulator_file, "w") as f:
            json.dump(pareto_designs, f, indent=2)

        self.pipeline_data["simulations"] = pareto_designs
        print("Phase 4 Complete. Simulation results and Pareto front calculated.")

    def test(self) -> None:
        print("Testing Phase 4: Gear Simulation")
        if "simulations" not in self.pipeline_data or not self.pipeline_data["simulations"]:
            print("Skipping Phase 4 test: No simulation data found in pipeline_data. Please run Phase 4 first.")
            return

        pareto_points = [item["pareto_point"] for item in self.pipeline_data["simulations"]]
        pareto_test_result = self._compare_step4(pareto_points)
        print(f"Pareto Front Test Result: {pareto_test_result}")
        print("Phase 4 Test Complete.")


if __name__ == "__main__":
    config = config()

    with open(config.pipeline_requirements_file) as f:
        problem: dict = json.load(f)

    with open(config.pipeline_geartrains_file) as f:
        geartrains: list = json.load(f)

    import pickle
    with open(os.path.join(config.pipeline_path, "phase3_req_inputs.pkl"), "rb") as f:
        req_inputs = pickle.load(f)

    phase = Phase4Evaluation(config, {
        "problem": problem,
        "geartrains": geartrains,
        "req_inputs": req_inputs,
    })

    if not config.run_test:
        phase.run()
    else:
        phase.test()

