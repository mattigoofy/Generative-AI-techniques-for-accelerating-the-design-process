import json
import os
import shutil

import numpy as np
from utils.config_file import config
from utils.esimft import eval_solutions

from phase1 import Phase1Problemdefinition
from phase3 import Phase3Implementation
from phase4 import Phase4Evaluation
from phase5 import Phase5Documentation




class Pipeline:

    INPUTS = {
        "Assignment easy": {
            "input": "Assignment_Machine_Design_step1_easy.txt",
            "expected_step1": "Assignment_Machine_Design.json",
        },
        "Assignment difficult": {
            "input": "Assignment_Machine_Design_step1_difficult.txt",
            "expected_step1": "Assignment_Machine_Design.json",
        },
        "Case study 9A easy": {
            "input": "machine_design_case_study_9A_step1_easy.txt",
            "expected_step1": "machine_design_case_study_9A.json",
        },
        "Case study 9A difficult": {
            "input": "machine_design_case_study_9A_step1_difficult.txt",
            "expected_step1": "machine_design_case_study_9A.json",
        },
        "Tremec easy": {
            "input": "tremec_step1_easy.txt",
            "expected_step1": "tremec.json",
        },
        "Tremec difficult": {
            "input": "tremec_step1_difficult.txt",
            "expected_step1": "tremec.json",
        },
    }

    def __init__(self, config_instance=None):
        self.config = config_instance or config()
        self.pipeline_data = {}
        self.phase1 = Phase1Problemdefinition(self.config, self.pipeline_data)
        self.phase3 = Phase3Implementation(self.config, self.pipeline_data)
        self.phase4 = Phase4Evaluation(self.config, self.pipeline_data)
        self.phase5 = Phase5Documentation(self.config, self.pipeline_data)

    def run(self, input_file: str = None) -> dict:
        if input_file:
            self.config.pipeline_input_file = input_file


        if os.path.exists(self.config.pipeline_path):
            shutil.rmtree(self.config.pipeline_path)
        os.makedirs(self.config.pipeline_path, exist_ok=True)

        self.phase1.run()
        self.phase3.run()
        self.phase4.run()
        self.phase5.run()

        return self.pipeline_data

    def test(self) -> dict:
        results = {}

        for test_name, test_info in self.INPUTS.items():
            results[test_name] = {}

            input_file = os.path.join(self.config.input_path, test_info["input"])
            expected_step1_file = os.path.join(self.config.expected_outputs_path, test_info["expected_step1"])

            if os.path.exists(self.config.pipeline_path):
                shutil.rmtree(self.config.pipeline_path)
            os.makedirs(self.config.pipeline_path)

            self.pipeline_data = {}
            self.phase1.pipeline_data = self.pipeline_data
            self.phase3.pipeline_data = self.pipeline_data
            self.phase4.pipeline_data = self.pipeline_data
            self.phase5.pipeline_data = self.pipeline_data

            self.phase1.run(input_file_path=input_file)

            step1_output = self.pipeline_data["problem"]
            results[test_name]["Step 1"] = self.phase1._compare_requirements(
                step1_output, self._load_json(expected_step1_file)
            )

            self.phase3.run()
            sim_results = eval_solutions(self.pipeline_data["geartrains"])
            expected = self._load_json(expected_step1_file)
            results[test_name]["Step 3"] = self.phase3._compare_step3(expected, sim_results)

            self.phase4.run()
            with open(self.config.pipeline_simulator_file) as f:
                step4_output = json.load(f)
            pareto_points = [item["pareto_point"] for item in step4_output]
            results[test_name]["Step 4"] = self.phase4._compare_step4(pareto_points)

        path_output = os.path.join(self.config.test_path, "pipeline.csv")
        self._write_latex_table(results, path_output)
        return results

    @staticmethod
    def _load_json(path: str) -> dict:
        with open(path) as f:
            return json.load(f)

    @staticmethod
    def _write_latex_table(results: dict, path: str) -> None:
        test_names = list(results.keys())
        output_tex = (
            f"\\begin{{tabular}}{{ l{'c'*len(test_names)} }}\n"
            f"\\toprule\n"
            f"Step & {' & '.join(test_names)} \\\\\n"
            f"\\midrule\n"
        )

        first = test_names[0]
        for step in results[first]:
            output_tex += f"\\multicolumn{{2}}{{l}}{{\\large\\bfseries {step}}} \\\\[3pt] \n"
            for metric in results[first][step]:
                output_tex += f"{metric.title().replace('_', ' ')}"
                for name in test_names:
                    val = results[name][step][metric]
                    if isinstance(val, bool):
                        output_tex += f" & {val}"
                    elif isinstance(val, int):
                        output_tex += f" & {val} \\%"
                    elif isinstance(val, (float, np.floating)):
                        output_tex += f" & {val:.2f}"
                    else:
                        output_tex += f" & {val}"
                output_tex += " \\\\\n"

        output_tex += (
            "\\bottomrule\n"
            "\\end{tabular}\n"
        )

        os.makedirs("output", exist_ok=True)
        with open(path, "w") as f:
            f.write(output_tex)

        print(f"Results saved to {path}")


if __name__ == "__main__":
    config = config()

    pipeline = Pipeline(config)

    if not config.run_test:
        pipeline.run()
    else:
        pipeline.test()
