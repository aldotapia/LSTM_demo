from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

from shiny import App, reactive, render, ui
from shinyswatch import theme

QUARTO_FILE = "document.qmd"
BASE_FEATURE_OPTIONS = [
    "dayl(s)",
    "prcp(mm/day)",
    "srad(W/m2)",
    "swe(mm)",
    "tmax(C)",
    "tmin(C)",
    "vp(Pa)",
]


def serialize_param(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return json.dumps(value)
    if isinstance(value, str):
        return json.dumps(value)
    return str(value)


def build_command(params: dict) -> list[str]:
    cmd = ["quarto", "render", QUARTO_FILE]
    for key, val in params.items():
        cmd.extend(["--execute-param", f"{key}={serialize_param(val)}"])
    output_file = params.get("output_file")
    if output_file:
        sanitized = output_file if output_file.lower().endswith(".pdf") else f"{output_file}.pdf"
        cmd.extend(["--output", sanitized])
    return cmd


app_ui = ui.page_fluid(
    ui.tags.head(
        ui.tags.link(rel="stylesheet", href="/assets/app.css"),
    ),
    ui.div(
        ui.tags.img(src="/assets/logo_mfl.png", style="max-height: 140px; width: auto; margin-bottom: 16px;"),
        style="display: flex; align-items: center; gap: 12px;",
    ),
    ui.h2("My first LSTM model"),
    ui.markdown(
        "Configure an end-to-end LSTM run: pick base features (or add PET/RH), choose normalization, train/val split, "
        "model hyperparameters (LSTM units/dropout, dense layers), loss/metrics, and a reproducibility seed. "
        "The app builds a `quarto render document.qmd` command with your selections (including output PDF name), "
        "executes it, and shows logs/status. Use the cards below to set values, preview the command, then click "
        "**Run Quarto** to generate the report with your choices."
    ),
    ui.card(
        ui.card_header("Experiment"),
        ui.input_text("exp_name", "Experiment name", "lstm_experiment_1"),
        ui.input_numeric("seed", "Random seed", 42, min=0),
        full_screen=True,
    ),
    ui.card(
        ui.card_header("Base variables"),
        ui.input_checkbox_group(
            "base_features",
            "Select input variables",
            choices={
                "dayl(s)": "dayl(s)",
                "prcp(mm/day)": "prcp(mm/day)",
                "srad(W/m2)": "srad(W/m2)",
                "swe(mm)": "swe(mm)",
                "tmax(C)": "tmax(C)",
                "tmin(C)": "tmin(C)",
                "vp(Pa)": "vp(Pa)",
            },
            selected=[
                "dayl(s)",
                "prcp(mm/day)",
                "srad(W/m2)",
                "swe(mm)",
                "tmax(C)",
                "tmin(C)",
                "vp(Pa)",
            ],
        ),
        full_screen=True,
    ),
    ui.card(
        ui.card_header("Feature engineering"),
        ui.input_switch("pet", "Include PET", True),
        ui.input_switch("rh", "Include RH", True),
        full_screen=True,
    ),
    ui.card(
        ui.card_header("Normalization"),
        ui.input_switch("norm", "Apply normalization", True),
        ui.input_select(
            "norm_technique",
            "Normalization technique",
            choices={"standard": "standard", "minmax": "minmax"},
            selected="minmax",
        ),
        full_screen=True,
    ),
    ui.card(
        ui.card_header("Data split"),
        ui.input_numeric("train_ratio", "Train ratio", 0.8, min=0.5, max=0.95, step=0.05),
        ui.input_numeric("validation_split", "Validation split (of train)", 0.2, min=0.05, max=0.5, step=0.05),
        full_screen=True,
    ),
    ui.card(
        ui.card_header("Model"),
        ui.input_numeric("lstm_units", "LSTM units", 32, min=1),
        ui.input_select("lstm_activation", "LSTM activation", choices=["tanh", "relu"], selected="tanh"),
        ui.input_numeric("lstm_dropout", "LSTM dropout", 0.2, min=0.0, max=0.9, step=0.05),
        ui.input_numeric("dense_units", "Dense units", 16, min=1),
        ui.input_numeric("dense_units_2", "Dense units (layer 2). If 0, no second layer", 8, min=0),
        full_screen=True,
    ),
    ui.card(
        ui.card_header("Training"),
        ui.input_numeric("seq_len", "Sequence length (days)", 24, min=1),
        ui.input_numeric("batch_size", "Batch size", 8, min=1),
        ui.input_numeric("lr", "Learning rate", 0.001, min=1e-6, max=1.0, step=0.0005),
        ui.input_numeric("epochs", "Epochs", 20, min=1),
        full_screen=True,
    ),
    ui.card(
        ui.card_header("Loss and metrics"),
        ui.input_select("loss_fn", "Loss function", choices=["mse", "mae"], selected="mse"),
        ui.input_select("metrics", "Metrics", choices=["mse", "mae"], selected="mae"),
        full_screen=True,
    ),
    ui.card(
        ui.card_header("Regularization"),
        ui.input_numeric("patience_early_stopping", "Patience (early stopping)", 8, min=1),
        ui.input_numeric("patience_reduce_lr", "Patience (reduce LR)", 3, min=1),
        ui.input_numeric("factor_reduce_lr", "Factor (reduce LR)", 0.5, min=0.05, max=1.0, step=0.05),
        full_screen=True,
    ),
    ui.card(
        ui.card_header("Output"),
        ui.input_text("output_file", "Output filename (.pdf)", "report.pdf"),
        full_screen=True,
    ),
    ui.card(
        ui.card_header("Run"),
        ui.input_action_button("run_quarto", "Run Quarto", class_="btn-success"),
        ui.hr(),
        ui.h4("Command preview"),
        ui.output_text_verbatim("command_preview"),
        ui.h4("Status"),
        ui.output_text("status_text"),
        ui.h4("Logs"),
        ui.output_text_verbatim("log_output"),
        full_screen=True,
    ),
    theme=theme.morph,
)


def server(input, output, session):
    run_status = reactive.Value("Idle")
    run_log = reactive.Value("No run yet.")
    last_command = reactive.Value("")

    def current_params():
        return {
            "exp_name": input.exp_name(),
            "pet": bool(input.pet()),
            "rh": bool(input.rh()),
            "norm": bool(input.norm()),
            "norm_technique": input.norm_technique(),
            "train_ratio": float(input.train_ratio()),
            "validation_split": float(input.validation_split()),
            "lstm_units": int(input.lstm_units()),
            "lstm_activation": input.lstm_activation(),
            "lstm_dropout": float(input.lstm_dropout()),
            "dense_units": int(input.dense_units()),
            "dense_units_2": int(input.dense_units_2()),
            "seq_len": int(input.seq_len()),
            "batch_size": int(input.batch_size()),
            "lr": float(input.lr()),
            "epochs": int(input.epochs()),
            "loss_fn": input.loss_fn(),
            "metrics": input.metrics(),
            "patience_early_stopping": int(input.patience_early_stopping()),
            "patience_reduce_lr": int(input.patience_reduce_lr()),
            "factor_reduce_lr": float(input.factor_reduce_lr()),
            "output_file": input.output_file(),
            "base_features_mask": "".join("1" if opt in input.base_features() else "0" for opt in BASE_FEATURE_OPTIONS),
            "base_features_list": input.base_features(),
            "base_features_csv": ",".join(input.base_features()),
            "seed": int(input.seed()),
        }

    @output
    @render.text
    def command_preview():
        params = current_params()
        cmd_parts = [shlex.quote(part) for part in build_command(params)]
        return " ".join(cmd_parts)

    @output
    @render.text
    def status_text():
        return run_status.get()

    @output
    @render.text
    def log_output():
        return run_log.get()

    @reactive.Effect
    @reactive.event(input.run_quarto)
    def _run_quarto():
        params = current_params()
        cmd = build_command(params)
        last_command.set(" ".join(shlex.quote(c) for c in cmd))
        run_status.set("Running...")
        run_log.set("Executing command...\n" + last_command.get())

        try:
            result = subprocess.run(
                cmd,
                cwd=Path(__file__).parent,
                capture_output=True,
                text=True,
                check=False,
            )
            output_lines = []
            if result.stdout:
                output_lines.append("STDOUT:\n" + result.stdout)
            if result.stderr:
                output_lines.append("STDERR:\n" + result.stderr)

            if result.returncode == 0:
                run_status.set("Completed")
            else:
                run_status.set(f"Failed (exit {result.returncode})")
            run_log.set("\n\n".join(output_lines) or "No output captured.")
        except FileNotFoundError:
            run_status.set("Failed")
            run_log.set("quarto executable not found. Ensure Quarto is installed and on PATH.")
        except Exception as exc:  # pragma: no cover
            run_status.set("Failed")
            run_log.set(f"Unexpected error: {exc}")


app = App(app_ui, server, static_assets={"/assets": Path(__file__).parent / "assets"})
