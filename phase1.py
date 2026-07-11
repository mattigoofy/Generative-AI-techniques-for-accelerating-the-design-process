import json
import os
import re
import csv
import time
import typing

import numpy as np

from utils.config_file import config
from utils.pipeline import llm_api_call
from phase import Phase


class Phase1Problemdefinition(Phase):
    JSON_INPUT_PROMPT: str = """
            Fill in the following JSON template.
            You must return ONLY valid JSON, but encapsulate it in markdown code block.
            Do not include comments or explanations.
        
            Rules:
            - input_motion_type and output_motion_type must be "R" (rotate) or "T" (translate)
            - output_motion_speed is a float in rad/s = RPM/60 * 2π
            - output_position is an array of 3 floats (meters)
            - output_motion_vector is an array of 3 values, each either 0, -1 or 1
            - bb is an array of 3 floats (meters): [x, y, z]
            - price is a float
            - optimize is a list of up to 3 items from: ["pos", "speed", "bb", "price"]
            - The input position is always [0, 0, 0]
            - The input motion vector is always [1, 0, 0]
            - The input motion speed is always 1 rad/s
        
            JSON template:
            {
              "input_motion_type": "",
              "output_motion_type": "",
              "output_motion_speed": 0.0,
              "output_position": [0.0, 0.0, 0.0],
              "output_motion_vector": [0, 0, 0],
              "bb": [0.0, 0.0, 0.0],
              "price": 0.0,
              "optimize": []
            }
            """

    @staticmethod
    def _ai_to_json(text: str) -> dict:
        """
        convert LLM output to JSON structure
        """
        # Remove markdown code block formatting
        try:
            json_string = re.search(r"```json(.*?)```", text, re.DOTALL).group(1).strip()
        except:
            raise Exception(f"Something wrong in the input text, couldnt convert to json:\n{text}")
        parsed_json: dict = json.loads(json_string)
        if isinstance(parsed_json, list):
            return parsed_json[0] # Take the first if multiple are returned
        else:
            return parsed_json

    @staticmethod
    def _compare_requirements(step1_output: dict, required: dict) -> dict:
        """
        Compare the result of the generated output to the required one
        """
        test = {}
        test["input_motion_type"] = (
            step1_output["input_motion_type"] == required["input_motion_type"]
        )
        test["output_motion_type"] = (
            step1_output["output_motion_type"] == required["output_motion_type"]
        )

        test["output_motion_speed"] = np.sqrt(
            (np.array(required["output_motion_speed"]) - np.array(step1_output["output_motion_speed"])
            )** 2
        )  # RMS
        test["output_position"] = np.linalg.norm(
            np.array(required["output_position"])
            - np.array(step1_output["output_position"])
        )

        test["output_motion_vector"] = (
            step1_output["output_motion_vector"] == required["output_motion_vector"]
        )
        test["bb"] = np.linalg.norm(np.array(required["bb"]) - np.array(step1_output["bb"]))
        test["price"] = np.sqrt(
            (np.array(required["price"]) - np.array(step1_output["price"])) ** 2
        )  # RMS
        test["optimize"] = step1_output["optimize"]

        return test

    def run(self, method: typing.Literal["baseline", "structured", "elicitron"] = "structured", input_file_path: str|None = None) -> None:
        """
        Run the first phase
        """
        print("Running Phase 1: Generating Requirements")
        match method:
            case "baseline":
                json_output = self.run_baseline(input_file_path) # Default to structured design
            case "structured":
                json_output = self.run_structured_design(input_file_path) # Default to structured design
            case "elicitron":
                json_output = self.run_elicitron(input_file_path) # Default to structured design


        if len(json_output["optimize"]) > 3:
            json_output["optimize"] = json_output["optimize"][:3]
        elif len(json_output["optimize"]) < 2:
            json_output["optimize"] = ["speed", "pos"]

        with open(self.config.pipeline_requirements_file, "w") as f:
            json.dump(json_output, f, indent=2)

        self.pipeline_data["problem"] = json_output

    def run_baseline(self, input_file_path: str|None = None) -> dict:
        """
        Running the baseline, this is mainly for testing against other methods
        """
        if input_file_path is None:
            input_file_path = self.config.pipeline_input_file

        print("Running Baseline method")
        with open(input_file_path) as f:
            input_text = f.read()

        json_structure = self.JSON_INPUT_PROMPT
        content_prompt: str = f"What is the aim of this document? List all functional requirements in a JSON-file with following structure: {json_structure}. Make sure it is a valid json (no calculations, ptyhon comments etc). For a maximum, set a value as low as possible"
        dev_prompt: str = f"You are extracting functional requirements from engineering documents: '{input_text}'. Only provide a JSON-file with following structure: {json_structure}"

        response: str = llm_api_call(["system", "user"], [content_prompt, dev_prompt])
        return self._ai_to_json(response)

    def run_structured_design(self, input_file_path: str|None = None) -> dict:
        """
        Running the method: Structured Functional Representation of Design
        """
        if input_file_path is None:
            input_file_path = self.config.pipeline_requirements_file

        class StructuredDesign:
            def __init__(
                self, dev_prompt: str, content_prompt: str, q0: str, qfr: str, qdp: str
            ):
                # Prompts
                self.dev_prompt = dev_prompt
                self.content_prompt = content_prompt
                self.q0 = q0
                self.qfr = qfr
                self.qdp = qdp
        
                # Arrays for storing outputs
                self.fr_dp_pairs = []
                self.dp_fr_pairs = []

            @staticmethod
            def get_top_n_items(text: str, n: int = 3):
                """Extracts the top `n` items from a bullet-pointed list of responses."""
                items = re.findall(r"\n-\s*(.*)", text)
                return items[:n] if items else []
        
            def _llm_api_call(self, context: str, query: str):
                """Reusable function to make an API call to the OpenAI API."""
                time.sleep(2)
                dev_content = self.dev_prompt.format(context=context)
                user_content = self.content_prompt.format(query=query)
        
                res = llm_api_call(["system", "user"], [dev_content, user_content])
        
                time.sleep(5)       # give some time for API to reset
                return res
        
            def generate_top_frs(self, context: str, n: int = 3):
                """Generate the top `n` Functional Requirements (FRs)."""
                response = self._llm_api_call(context=context, query=self.q0)
                return self.get_top_n_items(response, n)
        
            def generate_top_dps(self, fr_list: list, context: str, n: int = 3):
                """Generate the top `n` Design Parameters (DPs) for each FR."""
                for fr in fr_list:
                    dp_response = self._llm_api_call(
                        context=context, query=self.qdp.format(fr=fr)
                    )
                    top_dps = self.get_top_n_items(dp_response, n)
                    for dp in top_dps:
                        self.fr_dp_pairs.append((fr, dp))
                return self.fr_dp_pairs
        
            def extract_top_frs_for_dps(self, dp_list: list, context: str, n: int = 3):
                """Extract the top `n` FRs for each DP."""
                for dp in dp_list:
                    fr_response = self._llm_api_call(
                        context=context, query=self.qdp.format(fr=dp)
                    )
                    top_frs = self.get_top_n_items(fr_response, n)
                    for fr in top_frs:
                        self.dp_fr_pairs.append((dp, fr))
                return self.dp_fr_pairs
        
            def extract_specified_json(self, context: str, json_structure: str):
                query = f"format accoring to this json_structure, only return the json. {json_structure}"
                response = self._llm_api_call(context=context, query=query)
                return Phase1Problemdefinition._ai_to_json(response)

        print("Running Structured Design method")
        with open(self.config.pipeline_input_file) as f:
            document_text: str = f.read()

        sd = StructuredDesign(
            dev_prompt="You are extracting functional requirements from engineering documents: '{context}'. Provide a bullet-point list.",
            content_prompt="''{query}''",
            q0="What is the aim of this document? List all functional requirements in bullet points.",
            qfr="What is required for ''{dp_sup}'' to achieve ''{fr_sup}''?",
            qdp="How does this achieve ''{fr}''?",
        )

        # Step 1: Generate Top FRs
        frs = sd.generate_top_frs(document_text, n=3)

        # Step 2: Generate Top DPs for Each FR
        dp_pairs = sd.generate_top_dps(frs, document_text, n=3)

        # Step 3: Extract FRs for DPs
        dps = [dp for _, dp in dp_pairs]
        dp_fr_pairs = sd.extract_top_frs_for_dps(dps, document_text, n=3)

        # Conversion to json
        json_fr_qr = {}
        idx = 0
        for fr, dp in dp_pairs:
            json_fr_qr[str(idx)] = {"fr": fr, "dp": dp}
            idx += 1

        json_structure = self.JSON_INPUT_PROMPT

        return sd.extract_specified_json(
            context=f"{document_text}\n{json_fr_qr}", json_structure=json_structure
        )

    def run_elicitron(self, input_file_path: str|None = None) -> dict:
        """
        Running the function Elictron
        """
        if input_file_path is None:
            input_file_path = self.config.pipeline_requirements_file

        print("Running Elicitron method")
        with open(self.config.pipeline_input_file) as f:
            input_text = f.read()

        def generate_user_agents(product_description: str, number_of_agents: int) -> dict:
            json_structure: str = """{
                "name": {str},
                "description": {str},
                "reasoning_chain": {str: rational for creating the agent}
            }"""

            prompt: str = f"Generate {number_of_agents} diverse user personas for a {product_description}. Return as a list of profiles in a JSON-file with the requested format: {json_structure}"

            response: str = llm_api_call(["user"], [prompt])
            return self._ai_to_json(response)

        def simulate_experience(personas: list, product: str) -> list:
            json_structure: str = """{
                "name": {str},
                "description": {str},
                "reasoning_chain": {str: rational for creating the agent},
                "action": {Describe the first action you took with the product},
                "observation": {Note any observations or reactions during this action},
                "challenge": {Mention any difficuliteis or challenges faced},
            }"""

            output: list = []
            for pers in personas:
                prompt: str = f"Persona: {pers}. Product: {product}. Describe a experience using this product, focusing on Actions taken, Observations made, and Challenges faced. Return the next JSON-structure. Only create the new fields, copy the existing ones from personas. {json_structure}"
                response: str = llm_api_call(["user"], [prompt])
                output.append(self._ai_to_json(response))

            return output

        def interview_agent(personas_with_sim: list, questions: list) -> list:
            json_structure: str = """{
                "answer": {answer}
            }"""

            personas_with_interview: list = []

            for person in personas_with_sim:
                person_new = person
                answers: list = []
                for question in questions:
                    prompt = f"Based on this experience: {person}, answer the question: {question}. Provide the answer in a JSON-format: {json_structure}"
                    response: str = llm_api_call(["user"], [prompt])
                    answers.append(self._ai_to_json(response))

                person_new["questions"] = answers
                personas_with_interview.append(person_new)

            return personas_with_interview

        def analyze_needs(personas: list) -> list:
            needs: list = []
            for person in personas:
                for i in range(len(person["questions"])):
                    person_context = person.copy()
                    person_context["questions"] = person["questions"][i]

                    prompt = f"Analyze this transcript: {person_context}. Extract a list of specific user requirements and label them as 'Functional' or 'Latent'."
                    response: str = llm_api_call(["user"], [prompt])
                    needs.append(response)
            return needs

        def gen_report(requirements: list, context: str) -> dict:
            json_structure = self.JSON_INPUT_PROMPT

            prompt: str = f"""
            Analyze the following interview transcript: {requirements}. 
            This comes from this context: {context}
            List all functional requirements in a JSON-file with following structure: {json_structure}.
            For a maximum, set a value as low as possible.
            Only provide 1 final JSON-file and just the JSON-file. Nothing extra.
            """

            response: str = llm_api_call(["user"], [prompt])
            response_json: dict = self._ai_to_json(response)

            return response_json


        personas: dict = generate_user_agents(input_text, 3)
        experience: dict = simulate_experience(personas, input_text)
        questions: list[str] = ["What is the most important aspect of this design?"]
        interview: list = interview_agent(experience, questions)
        requirements: list = analyze_needs(interview)
        report: dict = gen_report(requirements, input_text)

        return report

    def test(self, input_file_path: str, solution_file_path: str) -> None:
        """
        Testing each method and writing it to a csv
        """

        def write_to_csv_error(errors: dict) -> list:
            current_row = []
            for key in errors:
               value = errors[key]
               if isinstance(value, bool):
                   current_row.append(value)
               elif isinstance(value, list):
                   current_row.append(f"{{ {'; '.join(errors[key])} }}")
               else:
                   current_row.append(f"{errors[key]:.2f}")
        
            return current_row

        print("Testing Phase 1: Requirements")
        # Load expected output
        with open(solution_file_path, "r") as f:
            required_output: dict = json.load(f)

        output_csv = [["Method", "In-motion", "Out-motion", "Speed error", "Pos error", "Motion vector", "Bb error", "Price error", "Optimize"]]

        # Test baseline
        baseline_json: dict = self.run_baseline(input_file_path)
        baseline_errors = self._compare_requirements(baseline_json, required_output)
        current_row = write_to_csv_error(baseline_errors)
        output_csv.append(["Baseline"] + current_row)
        time.sleep(5) # let API rest a little

        # Test structured design
        structured_json = self.run_structured_design(input_file_path)
        structured_errors = self._compare_requirements(structured_json, required_output)
        current_row = write_to_csv_error(structured_errors)
        output_csv.append(["Structured funcional representation of design"] + current_row)
        time.sleep(5) # let API rest a little

        # Test elicitron
        elicitron_json = self.run_elicitron(input_file_path)
        elicitron_errors = self._compare_requirements(elicitron_json, required_output)
        current_row = write_to_csv_error(elicitron_errors)
        output_csv.append(["Elicitron"] + current_row)
        time.sleep(5) # let API rest a little
        

        with open(os.path.join(self.config.test_path, "phase1.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(output_csv)

        print("Phase 1 Test Complete.")

if __name__ == "__main__":
    config = config()
    pipeline_data = {}

    phase = Phase1Problemdefinition(config, pipeline_data)

    if not config.run_test:
        phase.run()
    else:
        input_path = os.path.join(config.input_path, "Assignment_Machine_Design_step1_difficult.txt")
        expected_path = os.path.join(config.expected_outputs_path, "Assignment_Machine_Design.json")
        phase.test(input_path, expected_path)
