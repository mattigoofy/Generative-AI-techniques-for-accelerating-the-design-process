import json
import os
import sys
from typing import Any

import numpy as np
from utils.config_file import config
from utils.esimft import plot_2d_points, plot_3d_points_interactive
from utils.pipeline import llm_api_call

from phase import Phase


class Phase5Documentation(Phase):
    def run(self) -> None:
        print("Running Phase 5: Gear Check and Report Generation")

        problem: dict = self.pipeline_data["problem"]
        simulations: dict = self.pipeline_data["simulations"]

        try:
            with open(self.config.pipeline_matlab_simulator_file) as f:
                simulations: dict = json.load(f)
        except Exception as e:
            print(f"Exception, probably no matlab simulation done \n{e}")
            with open(self.config.pipeline_simulator_file) as f:
                simulations: dict = json.load(f)

        optimizations: list[str] = sorted(problem["optimize"])
        scenario: str = "_".join(optimizations)

        pareto_points: np.ndarray = np.array([s["pareto_point"] for s in simulations])

        html: list[str] = [
            "<!doctype html>",
            "<html>",
            "<head>",
            "<meta charset='utf-8'><title>Geartrain Documentation</title>",
            "<link rel='stylesheet' href='/static/css/5-output.css'>",
            "</head>",
            "<body>",
            "<h1>Geartrain Documentation</h1>",
            "<h2>Pareto front</h2>",
        ]

        if len(optimizations) == 2:
            png_path: str = f"5-pareto-front_{scenario}_.png"
            plot_2d_points(pareto_points, os.path.join(self.config.pipeline_path, png_path), "red")
            html.append(f"<p><img src='{png_path}' alt='Pareto front' /></p>")
        elif len(optimizations) == 3:
            png_path: str = f"5-pareto-front_{scenario}_.html"
            plot_3d_points_interactive(pareto_points, os.path.join(self.config.pipeline_path, png_path), "red")
            html.append(
                f"<p><iframe src='{png_path}' width='100%' height='600' frameBorder='0'></iframe></p>"
            )
            html.append("<details>")
            html.append("<summary>2D plots</summary>")
            html.append("<div style='display:flex;gap:8px'>")

            for i1, o1 in enumerate(optimizations):
                for i2, o2 in enumerate(optimizations):
                    if i1 >= i2:
                        continue

                    scenario_name: str = f"{o1}_{o2}"
                    png_path = f"5-pareto-front_{scenario_name}_.png"
                    sub_points: np.ndarray = np.column_stack(
                        [pareto_points[:, i1], pareto_points[:, i2]]
                    )

                    plot_2d_points(
                        sub_points, f"{os.path.join(self.config.pipeline_path, png_path)}", "red", f"Pareto front {o1} vs {o2}"
                    )
                    text_img = f"<img src='{png_path}' alt='Pareto front {o1} vs {o2}' style='max-width:33%'/>"
                    html.append(text_img)

            html.append("</div>")
            html.append("</details>")

        html.append("<h2>Detailed designs</h2>")
        html.extend(Phase5Documentation.create_html_from_comparison(self.config, problem, simulations))

        with open(self.config.pipeline_input_file) as f:
            input_text: str = f.read()

        context: str = f"Input text:\n{input_text}\n\nHTML file:\n" + "\n".join(html)

        query: str = """
            You are given a HTML document describing multiple evaluated geartrain designs with computed metrics, tables, and errors or results.  
            Using only the information present in that document, write a concise section titled "Design Summary and Selection Guidance".  
            Summarize the explored designs, highlight key trade-offs (e.g. accuracy, size, motion fidelity), and state when each type of design is preferable.  
            Return only this summary section in HTML(only return second headers and paraghraphs. No surrounding html (like doctype, style etc)); do not restate tables, metrics, or calculations, and do not invent data.
        """

        prompt: str = f"""
            {context}
            {query}
        """

        res: str = llm_api_call(["system"], [prompt])

        html.append(res)
        html.append("</body></html>")

        with open(os.path.join(self.config.pipeline_path, "5-output.html"), "w", encoding="utf-8") as f:
            f.write("\n".join(html))

        print("Phase 5 Complete. Report generated.")

    def test(self) -> None:
        print("Testing Phase 5: Gear Check and Report Generation")
        output_html_path = os.path.join(self.config.pipeline_path, "5-output.html")
        if os.path.exists(output_html_path):
            print(f"Output HTML report found at: {output_html_path}")
            with open(output_html_path, "r", encoding="utf-8") as f:
                content = f.read()
                if "<h1>Geartrain Documentation</h1>" in content:
                    print("HTML report contains expected title.")
                else:
                    print("HTML report does NOT contain expected title.")
        else:
            print("Output HTML report NOT found.")
        print("Phase 5 Test Complete.")

    @staticmethod
    def create_markdown_from_comparison(
        problem: dict, simulations: list[dict]
    ) -> list[str]:
        """Generate markdown comparison tables for problem vs simulations."""

        def fmt(v: Any) -> str:
            if isinstance(v, float):
                return f"{v:.4g}"
            if isinstance(v, (list, tuple)):
                return "[" + ", ".join(fmt(x) for x in v) + "]"
            return str(v)

        markdown = []
        for idx, simulation in enumerate(simulations):
            required_speed = np.array(problem["output_motion_speed"])
            actual_speed = np.array(simulation["output_motion_speed"])
            speed_error = float(np.sqrt((required_speed - actual_speed) ** 2))

            required_pos = np.array(problem["output_position"])
            actual_pos = np.array(simulation["output_position"])
            pos_error = float(np.linalg.norm(required_pos - actual_pos))

            bb_error = np.sqrt((problem["bb"] - simulation["bb"]) ** 2)
            price_error = float(np.sqrt((problem["price"] - simulation["price"]) ** 2))

            rows = [
                ("input_motion_type", fmt(problem["input_motion_type"]), fmt(simulation["input_motion_type"]),
                 "PASS" if simulation["input_motion_type"] == problem["input_motion_type"] else "FAIL"),
                ("output_motion_type", fmt(problem["output_motion_type"]), fmt(simulation["output_motion_type"]),
                 "PASS" if simulation["output_motion_type"] == problem["output_motion_type"] else "FAIL"),
                ("output_motion_vector", fmt(problem["output_motion_vector"]), fmt(simulation["output_motion_vector"]),
                 "PASS" if simulation["output_motion_vector"] == problem["output_motion_vector"] else "FAIL"),
                ("output_motion_speed", problem["output_motion_speed"], simulation["output_motion_speed"], speed_error),
                ("output_position", problem["output_position"], simulation["output_position"], pos_error),
                ("bb", problem["bb"], simulation["bb"], bb_error),
                ("price", problem["price"], simulation["price"], price_error),
            ]

            md_lines = [
                "<details>",
                f"<summary><h3 style='display:inline-block'>Design {idx + 1}</h3></summary>",
                " -> ".join(simulation["gear_train_sequence"]).replace("<", "").replace(">", ""),
                "",
                "| Specification | Requested (Problem) | Simulated | Result or error |",
                "|---|---|---|---|",
            ]
            for row in rows:
                spec, req, sim = row[0], row[1], row[2]
                res = row[3] if len(row) > 3 else ("PASS" if req == sim else "FAIL")
                md_lines.append(f"| {spec} | {fmt(req)} | {fmt(sim)} | {fmt(res) if isinstance(res, (int, float)) else res} |")
            md_lines.extend(["</details>", ""])
            markdown.extend(md_lines)

        return markdown

    @staticmethod
    def create_html_from_comparison(
        config, problem: dict, simulations: list[dict]
    ) -> list[str]:
        """Generate HTML comparison blocks for problem vs simulations."""

        def fmt(v: Any) -> str:
            if isinstance(v, float):
                return f"{v:.4g}"
            if isinstance(v, (list, tuple)):
                return "[" + ", ".join(fmt(x) for x in v) + "]"
            return str(v)

        html = []
        for idx, simulation in enumerate(simulations):
            required_speed = np.array(problem["output_motion_speed"])
            actual_speed = np.array(simulation["output_motion_speed"])
            speed_error = float(np.sqrt((required_speed - actual_speed) ** 2))

            required_pos = np.array(problem["output_position"])
            actual_pos = np.array(simulation["output_position"])
            pos_error = float(np.linalg.norm(required_pos - actual_pos))

            required_bb = np.array(problem["bb"])
            actual_bb = np.array(simulation["bb"])
            bb_error = np.linalg.norm(required_bb - actual_bb)
            price_error = float(np.sqrt((problem["price"] - simulation["price"]) ** 2))

            rows = [
                ("input_motion_type", fmt(problem["input_motion_type"]), fmt(simulation["input_motion_type"]),
                 "PASS" if simulation["input_motion_type"] == problem["input_motion_type"] else "FAIL"),
                ("output_motion_type", fmt(problem["output_motion_type"]), fmt(simulation["output_motion_type"]),
                 "PASS" if simulation["output_motion_type"] == problem["output_motion_type"] else "FAIL"),
                ("output_motion_vector", fmt(problem["output_motion_vector"]), fmt(simulation["output_motion_vector"]),
                 "PASS" if simulation["output_motion_vector"] == problem["output_motion_vector"] else "FAIL"),
                ("output_motion_speed", problem["output_motion_speed"], simulation["output_motion_speed"], speed_error),
                ("output_position", problem["output_position"], simulation["output_position"], pos_error),
                ("bb", problem["bb"], simulation["bb"], bb_error),
                ("price", problem["price"], simulation["price"], price_error),
            ]

            html.extend([
                "<details>",
                f"<summary><h3>Design {idx + 1}</h3></summary>",
                f"<p>{' -> '.join(simulation['gear_train_sequence']).replace('<', '').replace('>', '')}</p>",
                "<table border='1' cellpadding='6' cellspacing='0'>",
                "<thead><tr><th>Specification</th><th>Requested (Problem)</th><th>Simulated</th><th>Result or error</th></tr></thead>",
                "<tbody>",
            ])
            for row in rows:
                spec, req, sim = row[0], row[1], row[2]
                res = row[3] if len(row) > 3 else ("PASS" if req == sim else "FAIL")
                html.append(f"<tr><td>{spec}</td><td>{fmt(req)}</td><td>{fmt(sim)}</td><td>{fmt(res) if isinstance(res, (int, float)) else res}</td></tr>")
            html.extend(["</tbody>", "</table>"])

            visualiser_path = f"5-geartrain_vis_{idx + 1}.html"
            Phase5Documentation.visualise_geartrain(config, os.path.join(config.pipeline_path, visualiser_path), simulation["gear_train_sequence"])
            html.append(f"<p><iframe src='{visualiser_path}' width='100%' height='600' frameBorder='0'></iframe></p>")

            try:
                simulations_stages = list(simulation["matlab_sim"].values())
                html.extend([
                    "<table border='1' cellpadding='6' cellspacing='0' class='matlab_sim'>",
                    "<thead><tr><th>Stage</th><th>Name</th><th>Torque (Nm)</th><th>Speed (rad/s)</th><th>Power (W)</th></tr></thead>",
                    "<tbody>",
                ])
                for stage_idx, stage in enumerate(simulations_stages):
                    html.append(
                        f"<tr><td>{stage_idx + 1}</td><td>{fmt(stage['stage_name'])}</td>"
                        f"<td>{fmt(stage['torque'])}</td><td>{fmt(stage['speed'])}</td><td>{fmt(stage['power'])}</td></tr>"
                    )
                    if stage_idx < len(simulations_stages) - 1:
                        current_power = float(stage["power"])
                        next_stage_power = float(simulations_stages[stage_idx + 1]["power"])
                        efficiency = next_stage_power / current_power * 100
                        html.append(f"<tr class='efficiency'><td colspan='5'>&darr; Efficiency = {fmt(efficiency)}%</td></tr>")
                html.extend(["</tbody>", "</table>"])
                input_power = float(simulations_stages[0]["power"])
                output_power = float(simulations_stages[-1]["power"])
                total_efficiency = output_power / input_power * 100
                html.append(f"<h4>Total efficiency: {fmt(total_efficiency)}%</h4>")
            except KeyError:
                pass
            except Exception as e:
                print(f"Exception occurred: {e}")
                pass

            html.extend(["</details>"])

        return html

    @staticmethod
    def visualise_geartrain(config, file: str, sequence: list[str]):
        import math
        from decimal import Decimal as D

        args = config
        CATALOGUE_PATH = args.catalogue_path
        SHOW_HELPERS = True
        COLORS = {"mesh": "red", "translate": "gray", "gears": "black", "shaft": "black", "text": "black"}

        DIR_TO_VEC = {"x": np.array([1, 0, 0]), "y": np.array([0, 1, 0]), "z": np.array([0, 0, 1])}
        ortho1 = {"x": "y", "y": "z", "z": "x"}
        ortho2 = {"x": "z", "y": "x", "z": "y"}

        with open(CATALOGUE_PATH, "r") as f:
            catalogue = json.load(f)

        import plotly.graph_objects as go

        gears = []
        lines = []

        def record_gear(center, r, tok, normal_dir):
            gears.append((tok, center.copy(), float(r), normal_dir))

        def record_line(kind, p1, p2):
            lines.append((kind, p1.copy(), p2.copy()))

        def ring_points(center_xyz_float, r, normal_dir, n=90):
            t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=True)
            cx, cy, cz = center_xyz_float.tolist()
            if normal_dir == "z":
                x = cx + r * np.cos(t); y = cy + r * np.sin(t); z = np.full_like(x, cz)
            elif normal_dir == "y":
                x = cx + r * np.cos(t); z = cz + r * np.sin(t); y = np.full_like(x, cy)
            else:
                y = cy + r * np.cos(t); z = cz + r * np.sin(t); x = np.full_like(y, cx)
            return np.stack([x, y, z], axis=1)

        curr = np.array([D(0), D(0), D(0)])
        start_position = curr.copy()
        curr_dir = "x"
        hypoid_sign = D(1)
        t_sign = D(1)

        i = 0
        while i < len(sequence) - 1:
            i += 1
            tok = sequence[i]

            if (("MSGA" in tok) or ("SBSG" in tok) or ("MMSG" in tok) or ("AG" in tok) or ("SWG" in tok)
                    or (("MHP" in tok) and ("R" in tok))):
                r = D(catalogue[tok]["outside_dia"] / 2)
                record_gear(curr, r, tok, curr_dir)

            elif tok.startswith("SH-") or ("MRGF" in tok) or (("MHP" in tok) and ("L" in tok)):
                if tok.startswith("SH-"):
                    L = D(0) if tok == "SH-*" else D(catalogue[tok]["total_length"])
                else:
                    L = D(catalogue[tok]["total_length"])
                p1 = curr.copy()
                curr += DIR_TO_VEC[curr_dir] * (L * hypoid_sign)
                record_line("shaft", p1, curr)

            elif "mesh" in tok:
                sign_ = 1 if "plus" in tok else -1
                prev_tok = sequence[i - 1]
                next_tok = sequence[i + 1]
                p1 = curr.copy()

                if ("MSGA" in prev_tok) and ("MSGA" in next_tok):
                    r1 = D(catalogue[prev_tok]["pitch_dia"]) / 2
                    r2 = D(catalogue[next_tok]["pitch_dia"]) / 2
                    if "1st" in tok:
                        curr += DIR_TO_VEC[ortho1[curr_dir]] * sign_ * (r1 + r2)
                    elif "2nd" in tok:
                        curr += DIR_TO_VEC[ortho2[curr_dir]] * sign_ * (r1 + r2)
                    else:
                        raise ValueError(f"mesh token missing 1st/2nd: {tok}")

                elif ("MHP" in next_tok) and ("MHP" in prev_tok):
                    if "R" in prev_tok:
                        hypoid_sign *= D(-1)
                        e1 = D(catalogue[prev_tok]["mounting_distance"])
                        i1 = D(catalogue[prev_tok]["total_length"]) / 2
                        e2 = D(catalogue[next_tok]["mounting_distance"])
                        l = D(catalogue[prev_tok]["offset"])
                        if "1st" in tok:
                            curr += (DIR_TO_VEC[curr_dir] * ((e1 - i1) * t_sign)
                                     + DIR_TO_VEC[ortho1[curr_dir]] * (sign_ * l)
                                     + DIR_TO_VEC[ortho2[curr_dir]] * (sign_ * e2))
                            curr_dir = ortho2[curr_dir]
                        elif "2nd" in tok:
                            curr += (DIR_TO_VEC[curr_dir] * ((e1 - i1) * t_sign)
                                     + DIR_TO_VEC[ortho2[curr_dir]] * (sign_ * l)
                                     + DIR_TO_VEC[ortho1[curr_dir]] * (-sign_ * e2))
                            curr_dir = ortho1[curr_dir]
                        else:
                            raise ValueError(f"mesh token missing 1st/2nd: {tok}")

                    if "L" in prev_tok:
                        e1 = D(catalogue[prev_tok]["mounting_distance"])
                        i2 = D(catalogue[next_tok]["total_length"]) / 2
                        e2 = D(catalogue[next_tok]["mounting_distance"])
                        l = D(catalogue[prev_tok]["offset"])
                        if "1st" in tok:
                            curr += (DIR_TO_VEC[curr_dir] * (e1 * t_sign)
                                     + DIR_TO_VEC[ortho1[curr_dir]] * (-sign_ * l)
                                     + DIR_TO_VEC[ortho2[curr_dir]] * (-sign_ * (e2 - i2)))
                            curr_dir = ortho2[curr_dir]
                        elif "2nd" in tok:
                            curr += (DIR_TO_VEC[curr_dir] * (e1 * t_sign)
                                     + DIR_TO_VEC[ortho1[curr_dir]] * (-sign_ * (e2 - i2))
                                     + DIR_TO_VEC[ortho2[curr_dir]] * (sign_ * l))
                            curr_dir = ortho1[curr_dir]
                        else:
                            raise ValueError(f"mesh token missing 1st/2nd: {tok}")

                elif (("SBSG" in prev_tok and "SBSG" in next_tok)
                      or ("MMSG" in prev_tok and "MMSG" in next_tok)):
                    e1 = D(catalogue[prev_tok]["mounting_distance"])
                    e2 = D(catalogue[next_tok]["mounting_distance"])
                    i1 = D(catalogue[prev_tok]["total_length"] / 2)
                    i2 = D(catalogue[next_tok]["total_length"] / 2)
                    if "1st" in tok:
                        curr += (DIR_TO_VEC[curr_dir] * (e1 - i1) * t_sign
                                 + DIR_TO_VEC[ortho1[curr_dir]] * sign_ * (e2 - i2))
                        curr_dir = ortho1[curr_dir]
                    elif "2nd" in tok:
                        curr += (DIR_TO_VEC[curr_dir] * (e1 - i1) * t_sign
                                 + DIR_TO_VEC[ortho2[curr_dir]] * sign_ * (e1 - i1))
                        curr_dir = ortho2[curr_dir]
                    else:
                        raise ValueError(f"mesh token missing 1st/2nd: {tok}")

                elif ("SWG" in prev_tok) or ("SWG" in next_tok):
                    r1 = D(catalogue[prev_tok]["pitch_dia"]) / 2
                    r2 = D(catalogue[next_tok]["pitch_dia"]) / 2
                    if "1st" in tok:
                        curr += DIR_TO_VEC[ortho1[curr_dir]] * sign_ * (r1 + r2)
                        curr_dir = ortho2[curr_dir]
                    elif "2nd" in tok:
                        curr += DIR_TO_VEC[ortho2[curr_dir]] * sign_ * (r1 + r2)
                        curr_dir = ortho1[curr_dir]
                    else:
                        raise ValueError(f"mesh token missing 1st/2nd: {tok}")

                elif ("MRGF" in prev_tok) or ("MRGF" in next_tok):
                    if "MRGF" in prev_tok:
                        total_length = D(catalogue[prev_tok]["total_length"])
                        height = D(catalogue[prev_tok]["height_to_pitch"]) / 2
                        pitch_r = D(catalogue[next_tok]["pitch_dia"]) / 2
                        if "1st" in tok:
                            curr += (DIR_TO_VEC[curr_dir] * total_length
                                     + DIR_TO_VEC[ortho1[curr_dir]] * sign_ * (height + pitch_r))
                            curr_dir = ortho2[curr_dir]
                        elif "2nd" in tok:
                            curr += (DIR_TO_VEC[curr_dir] * total_length
                                     + DIR_TO_VEC[ortho2[curr_dir]] * sign_ * (height + pitch_r))
                            curr_dir = ortho1[curr_dir]
                        else:
                            raise ValueError(f"mesh token missing 1st/2nd: {tok}")
                    elif "MRGF" in next_tok:
                        height = D(catalogue[next_tok]["height_to_pitch"]) / 2
                        pitch_r = D(catalogue[prev_tok]["pitch_dia"]) / 2
                        if "1st" in tok:
                            curr += DIR_TO_VEC[ortho1[curr_dir]] * sign_ * (height + pitch_r)
                            curr_dir = ortho2[curr_dir]
                        elif "2nd" in tok:
                            curr += DIR_TO_VEC[ortho2[curr_dir]] * sign_ * (height + pitch_r)
                            curr_dir = ortho1[curr_dir]
                        else:
                            raise ValueError(f"mesh token missing 1st/2nd: {tok}")

                if SHOW_HELPERS:
                    record_line("mesh", p1, curr)

            elif "translate" in tok:
                t_sign = D(1) if "plus" in tok else D(-1)
                p1 = curr.copy()
                nxt = sequence[i + 1]

                if nxt == "SH-*":
                    length = D(0)
                    prev_tok = sequence[i - 1]
                    next2_tok = sequence[i + 2]
                    if prev_tok == "<start>" or ("MHP" in prev_tok and "R" in prev_tok):
                        pass
                    else:
                        length += D(catalogue[prev_tok]["total_length"] / 2)
                    if next2_tok == "<end>" or ("MHP" in prev_tok and "R" in prev_tok):
                        pass
                    else:
                        length += D(catalogue[next2_tok]["total_length"] / 2)
                    curr += DIR_TO_VEC[curr_dir] * (t_sign * length)
                    if SHOW_HELPERS:
                        record_line("translate", p1, curr)
                else:
                    length = D(catalogue[nxt]["total_length"])
                    curr += DIR_TO_VEC[curr_dir] * (t_sign * length)
                    hypoid_sign = t_sign
                    if SHOW_HELPERS:
                        record_line("translate", p1, curr)
                    i += 1
                    continue

                if SHOW_HELPERS:
                    record_line("translate", p1, curr)

            end_position = curr.copy()

        fig = go.Figure()

        for kind, p1, p2 in lines:
            if kind != "shaft":
                continue
            fig.add_trace(go.Scatter3d(
                x=[float(p1[0]), float(p2[0])], y=[float(p1[1]), float(p2[1])], z=[float(p1[2]), float(p2[2])],
                mode="lines", line=dict(color=COLORS["shaft"], width=25), hoverinfo="skip", showlegend=False,
            ))

        if SHOW_HELPERS:
            style = {"mesh": dict(color=COLORS["mesh"], width=25, dash="dash"),
                     "translate": dict(color=COLORS["translate"], width=15)}
            for kind, p1, p2 in lines:
                if kind in style:
                    fig.add_trace(go.Scatter3d(
                        x=[float(p1[0]), float(p2[0])], y=[float(p1[1]), float(p2[1])], z=[float(p1[2]), float(p2[2])],
                        mode="lines", line=style[kind], hoverinfo="skip", showlegend=False,
                    ))

        cx, cy, cz, txt = [], [], [], []
        for tok, center, r, normal_dir in gears:
            center_f = np.array([float(center[0]), float(center[1]), float(center[2])], dtype=float)
            pts = ring_points(center_f, r, normal_dir, n=100)
            fig.add_trace(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="lines", line=dict(color=COLORS["gears"], width=5), hoverinfo="skip", showlegend=False,
            ))
            cx.append(center_f[0]); cy.append(center_f[1]); cz.append(center_f[2]); txt.append(tok)

        fig.add_trace(go.Scatter3d(
            x=cx, y=cy, z=cz, mode="markers+text",
            marker=dict(size=4, color=COLORS["text"]), text=txt, textposition="top center", showlegend=False,
        ))

        fig.add_trace(go.Scatter3d(
            x=[start_position[0]], y=[start_position[1]], z=[start_position[2]],
            mode="text", text=["START"], textposition="top center",
            textfont=dict(size=20, color=COLORS["text"]), showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=[end_position[0]], y=[end_position[1]], z=[end_position[2]],
            mode="text", text=["END"], textposition="top center",
            textfont=dict(size=20, color=COLORS["text"]), showlegend=False,
        ))

        fig.update_layout(
            title="Geartrain (3D)", template="plotly_white",
            scene=dict(aspectmode="data", xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        fig.write_html(file, include_plotlyjs=True, full_html=True)


if __name__ == "__main__":
    config = config()

    with open(config.pipeline_requirements_file) as f:
        problem: dict = json.load(f)

    try:
        with open(config.pipeline_matlab_simulator_file) as f:
            simulations: dict = json.load(f)
    except Exception:
        with open(config.pipeline_simulator_file) as f:
            simulations: dict = json.load(f)

    phase = Phase5Documentation(config, {
        "problem": problem,
        "simulations": simulations,
    })

    if not config.run_test:
        phase.run()
    else:
        phase.test()

