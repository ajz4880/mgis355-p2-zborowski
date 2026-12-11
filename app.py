# ============================================================
# THAT A BOY GOALTENDING - TRAINING ANALYTICS
# MGIS 355 - Project 2
# Alex Zborowski
# ============================================================

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


st.set_page_config(
    page_title="That A Boy Goaltending - Training Analytics",
    page_icon="🥍",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"


@st.cache_resource
def load_model():
    """Load the trained model once and reuse it in the application."""
    return joblib.load(PROJECT_DIR / "model.joblib")


@st.cache_data
def load_application_data():
    """Load aggregate model metadata and CSV results used by the dashboard."""
    with open(PROJECT_DIR / "model_metadata.json", "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return {
        "metadata": metadata,
        "training_priorities": pd.read_csv(DATA_DIR / "training_priorities.csv"),
        "model_comparison": pd.read_csv(DATA_DIR / "model_comparison.csv"),
        "cost_comparison": pd.read_csv(DATA_DIR / "cost_comparison.csv"),
        "zone_performance": pd.read_csv(DATA_DIR / "zone_performance.csv"),
        "threshold_analysis": pd.read_csv(DATA_DIR / "threshold_analysis.csv"),
    }


model = load_model()
data = load_application_data()
metadata = data["metadata"]
training_priorities = data["training_priorities"]
model_comparison = data["model_comparison"]
cost_comparison = data["cost_comparison"]
zone_performance = data["zone_performance"]
threshold_analysis = data["threshold_analysis"]

historical_shots = int(training_priorities["Shot_Count"].sum())
historical_saves = int(training_priorities["Saves"].sum())
historical_save_percentage = historical_saves / historical_shots
testing_shots = int(
    cost_comparison.iloc[0][
        ["True Negatives", "False Positives", "False Negatives", "True Positives"]
    ].sum()
)
total_shots_analyzed = historical_shots + testing_shots

st.title("That A Boy Goaltending")
st.subheader("Training Analytics Dashboard")
st.write(
    "A coaching dashboard for identifying difficult, frequently encountered "
    "lacrosse shooting locations and supporting training decisions."
)
st.caption(
    "Intended users: lacrosse goalie coaches and goalie trainers. This tool is "
    "based on 2019–2021 PLL shot observations."
)

st.subheader("Business question")
st.write(
    "Which shooting locations should receive greater training attention based on "
    "shot difficulty and historical frequency?"
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Total shots analyzed", f"{total_shots_analyzed:,}")
kpi2.metric("Historical shot count", f"{historical_shots:,}")
kpi3.metric("Seasons analyzed", "3", delta="2 historical • 1 testing")
kpi4.metric("Observed Save %", f"{historical_save_percentage:.2%}")

st.warning(
    "This model is a supplemental coaching tool, not a replacement for coaching "
    "judgment or in-game practice. In testing cost, it did not outperform the "
    "baseline prior model."
)

training_tab, predictor_tab, performance_tab = st.tabs(
    ["Training Priorities", "Shot Difficulty Predictor", "Model Performance"]
)


with training_tab:
    st.subheader("Shooting-zone visualization")

    metric_options = {
        "Training Priority": (
            "Training_Priority_Score",
            "Expected goals per 100 historical shots",
        ),
        "Shot Frequency": ("Shot_Frequency", "Shot frequency"),
        "Observed Save Percentage": ("Observed_Save_Percentage", "Observed save percentage"),
        "Predicted Goal Probability": (
            "Average_Predicted_Goal_Probability",
            "Predicted goal probability",
        ),
    }
    selected_metric_label = st.selectbox(
        "Select shooting zone visualization metric",
        list(metric_options.keys()),
    )
    selected_metric, selected_metric_name = metric_options[selected_metric_label]

    from matplotlib.patches import Circle, Rectangle, Wedge

    zone_lookup = {
        (row.range_zone, row.side_zone): row for row in training_priorities.itertuples()
    }
    metric_min = float(training_priorities[selected_metric].min())
    metric_max = float(training_priorities[selected_metric].max())
    if selected_metric == "Training_Priority_Score":
        metric_min *= 100
        metric_max *= 100
    normalize = plt.Normalize(metric_min, metric_max)
    cmap = plt.cm.RdYlBu_r

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_aspect("equal")
    ax.set_xlim(-31, 31)
    ax.set_ylim(-5, 31)

    distance_bounds = [(0, 7), (7, 12), (12, 30)]
    range_labels = ["Inside", "Mid-range", "Outside"]
    side_specs = [
        ("Left", 120, 180),
        ("Middle", 60, 120),
        ("Right", 0, 60),
    ]

    for (inner_radius, outer_radius), range_label in zip(distance_bounds, range_labels):
        for side_label, theta1, theta2 in side_specs:
            row = zone_lookup[(range_label, side_label)]
            value = float(getattr(row, selected_metric))
            display_value = value * 100 if selected_metric == "Training_Priority_Score" else value
            patch = Wedge(
                (0, 0),
                outer_radius,
                theta1,
                theta2,
                width=outer_radius - inner_radius,
                facecolor=cmap(normalize(display_value)),
                edgecolor="black",
                linewidth=1,
            )
            ax.add_patch(patch)

            middle_radius = (inner_radius + outer_radius) / 2
            middle_angle = np.deg2rad((theta1 + theta2) / 2)
            label_x = middle_radius * np.cos(middle_angle)
            label_y = middle_radius * np.sin(middle_angle)
            if selected_metric in (
                "Training_Priority_Score",
                "Shot_Frequency",
                "Observed_Save_Percentage",
                "Average_Predicted_Goal_Probability",
            ):
                if selected_metric in (
                    "Shot_Frequency",
                    "Observed_Save_Percentage",
                    "Average_Predicted_Goal_Probability",
                ):
                    label_text = f"{value:.1%}"
                elif selected_metric == "Training_Priority_Score":
                    label_text = f"{value * 100:.1f}"
                else:
                    label_text = f"{value:.3f}"
            else:
                label_text = f"{value:.2f}"
            text_color = "white" if normalize(display_value) < 0.48 else "black"
            ax.text(
                label_x,
                label_y,
                label_text,
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color=text_color,
            )

    ax.text(27, 7.5, "7 yd", ha="center", va="bottom", fontsize=8)
    ax.text(27, 12.5, "12 yd", ha="center", va="bottom", fontsize=8)
    ax.text(27, 30.5, "30 yd", ha="center", va="bottom", fontsize=8)
    ax.plot([0, 30 * np.cos(np.deg2rad(30))], [0, 30 * np.sin(np.deg2rad(30))], color="gray", linestyle="--", linewidth=1)
    ax.plot([0, -30 * np.cos(np.deg2rad(30))], [0, 30 * np.sin(np.deg2rad(30))], color="gray", linestyle="--", linewidth=1)
    ax.text(12, 21, "+30°", fontsize=8, ha="center")
    ax.text(-12, 21, "−30°", fontsize=8, ha="center")
    ax.plot([-30, 30], [0, 0], color="black", linewidth=3)
    ax.add_patch(Rectangle((-4.5, -2.2), 9, 2.2, facecolor="#F2F2F2", edgecolor="black", linewidth=2))
    ax.plot([-3.8, 3.8], [-0.1, -0.1], color="red", linewidth=1)
    ax.add_patch(Circle((0, 0), 5, fill=False, edgecolor="#D2A300", linewidth=2))
    ax.text(0, -3.8, "GOAL", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(-31, 31, "Left (map orientation)", ha="left", va="top", fontsize=9)
    ax.text(31, 31, "Right (map orientation)", ha="right", va="top", fontsize=9)

    sm = plt.cm.ScalarMappable(norm=normalize, cmap=cmap)
    sm.set_array([])
    colorbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.04)
    colorbar.set_label(selected_metric_name)

    ax.set_title(f"Shooting Zone Map — {selected_metric_name}")
    ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig)

    top_zone = training_priorities.iloc[0]
    lowest_save_zone = training_priorities.loc[
        training_priorities["Observed_Save_Percentage"].idxmin()
    ]

    high_col, low_col = st.columns(2)
    with high_col:
        st.markdown("### Highest training priority zone")
        st.write(
            f"**{top_zone['range_zone']} / {top_zone['side_zone']}** — "
            f"rank #{int(top_zone['Priority_Rank'])}, expected goals "
            f"{top_zone['Training_Priority_Score'] * 100:.1f} per 100 historical shots."
        )
    with low_col:
        st.markdown("### Lowest observed save percentage")
        st.write(
            f"**{lowest_save_zone['range_zone']} / {lowest_save_zone['side_zone']}** — "
            f"observed save percentage {lowest_save_zone['Observed_Save_Percentage']:.1%}."
        )

    st.info(
        f"Coaching recommendation: prioritize **{top_zone['range_zone']} / "
        f"{top_zone['side_zone']}** shooting repetitions. This location combines "
        f"{top_zone['Shot_Frequency']:.1%} historical frequency with a "
        f"{top_zone['Average_Predicted_Goal_Probability']:.1%} average predicted goal "
        f"probability. Training priorities describe location-level difficulty and "
        "frequency, not individual goalie weaknesses."
    )

    st.subheader("Ranked training priorities")
    st.write(
        "Priority combines how often a shooting zone appears with the model's "
        "average predicted goal probability."
    )

    readable_columns = {
        "Priority_Rank": "Priority Rank",
        "range_zone": "Range Zone",
        "side_zone": "Side Zone",
        "Shot_Count": "Shot Count",
        "Saves": "Saves",
        "Goals": "Goals",
        "Observed_Save_Percentage": "Observed Save Percentage",
        "Shot_Frequency": "Shot Frequency",
        "Average_Predicted_Goal_Probability": "Predicted Goal Probability",
        "Training_Priority_Score": "Expected Goals per 100 Historical Shots",
    }
    display_priorities = training_priorities.rename(columns=readable_columns).copy()
    display_priorities["Observed Save Percentage"] = display_priorities[
        "Observed Save Percentage"
    ].map(lambda value: f"{value:.1%}")
    display_priorities["Shot Frequency"] = display_priorities["Shot Frequency"].map(
        lambda value: f"{value:.1%}"
    )
    display_priorities["Predicted Goal Probability"] = display_priorities[
        "Predicted Goal Probability"
    ].map(lambda value: f"{value:.1%}")
    display_priorities["Expected Goals per 100 Historical Shots"] = display_priorities[
        "Expected Goals per 100 Historical Shots"
    ].map(lambda value: f"{value * 100:.1f}")

    st.dataframe(display_priorities, use_container_width=True, hide_index=True)

    chart_col, detail_col = st.columns([2, 1])
    with chart_col:
        fig, ax = plt.subplots(figsize=(9, 5))
        labels = (
            training_priorities["range_zone"]
            + " / "
            + training_priorities["side_zone"]
        )
        sns.barplot(
            x=(training_priorities["Training_Priority_Score"] * 100).to_numpy(),
            y=labels.to_numpy(),
            hue=labels.to_numpy(),
            legend=False,
            palette="Reds_r",
            ax=ax,
        )
        ax.set_xlabel("Expected goals per 100 historical shots")
        ax.set_ylabel("Shooting zone")
        ax.set_title("Highest-priority shooting zones")
        fig.tight_layout()
        st.pyplot(fig)

    with detail_col:
        top_zone = training_priorities.iloc[0]
        st.markdown("### Highest-priority zone")
        st.metric(
            "Priority rank",
            f"#{int(top_zone['Priority_Rank'])}",
        )
        st.write(f"**Zone:** {top_zone['range_zone']} / {top_zone['side_zone']}")
        st.write(f"**Shot count:** {int(top_zone['Shot_Count']):,}")
        st.write(
            f"**Observed save percentage:** "
            f"{top_zone['Observed_Save_Percentage']:.1%}"
        )
        st.write(
            f"**Predicted goal probability:** "
            f"{top_zone['Average_Predicted_Goal_Probability']:.1%}"
        )


with predictor_tab:
    st.subheader("Estimate a shot's save difficulty")
    st.write(
        "Enter a shot location within the model's 2019 training range. "
        "The result estimates the probability of a save among shots on goal, "
        "not the probability of any shot attempt."
    )

    distance_range = metadata["feature_ranges"]["distance_yards"]
    angle_range = metadata["feature_ranges"]["angle_degrees"]

    input_col, result_col = st.columns([1, 2])
    with input_col:
        distance = st.slider(
            "Distance (yards)",
            min_value=float(distance_range["min"]),
            max_value=float(distance_range["max"]),
            value=10.0,
            step=0.01,
        )
        st.caption(
            f"Supported range: {distance_range['min']:.2f} to "
            f"{distance_range['max']:.2f} yards"
        )
        angle = st.slider(
            "Angle (degrees)",
            min_value=float(angle_range["min"]),
            max_value=float(angle_range["max"]),
            value=0.0,
            step=0.01,
        )
        st.caption(
            f"Supported range: {angle_range['min']:.2f} to "
            f"{angle_range['max']:.2f} degrees"
        )
        st.caption(
            "Negative angles are left, 0 is middle, and positive angles are right."
        )

    shot_features = pd.DataFrame(
        [{"distance_yards": distance, "angle_degrees": angle}],
    )
    save_probability = float(model.predict_proba(shot_features)[0, 1])
    goal_probability = 1 - save_probability
    threshold = float(metadata["selected_threshold"])

    if distance < 7:
        range_zone = "Inside"
    elif distance < 12:
        range_zone = "Mid-range"
    else:
        range_zone = "Outside"

    if angle < -30:
        side_zone = "Left"
    elif angle > 30:
        side_zone = "Right"
    else:
        side_zone = "Middle"

    zone_stats = training_priorities.loc[
        (training_priorities["range_zone"] == range_zone)
        & (training_priorities["side_zone"] == side_zone)
    ].iloc[0]

    with result_col:
        result1, result2 = st.columns(2)
        result1.metric("Predicted save probability", f"{save_probability:.2%}")
        result2.metric("Predicted goal probability", f"{goal_probability:.2%}")

        st.write(f"**Zone:** {range_zone} / {side_zone}")
        stat1, stat2, stat3 = st.columns(3)
        stat1.metric("Historical shot frequency", f"{zone_stats['Shot_Frequency']:.1%}")
        stat2.metric("Observed save percentage", f"{zone_stats['Observed_Save_Percentage']:.1%}")
        stat3.metric("Training priority rank", f"#{int(zone_stats['Priority_Rank'])}")

        st.write(
            f"**Predicted save probability:** {save_probability:.2%} | "
            f"**Validation-selected coaching threshold:** {threshold:.2%}"
        )
        if save_probability < threshold:
            coaching_action = "Additional training attention"
            st.warning(
                f"{coaching_action} recommended for a {distance:.1f}-yard shot at "
                f"{angle:.1f} degrees in {range_zone} / {side_zone}. The predicted "
                f"save probability is {save_probability:.2%}, below the "
                f"{threshold:.2%} threshold (zone rank #{int(zone_stats['Priority_Rank'])})."
            )
        else:
            coaching_action = "Standard training attention"
            st.success(
                f"{coaching_action} recommended for a {distance:.1f}-yard shot at "
                f"{angle:.1f} degrees in {range_zone} / {side_zone}. The predicted "
                f"save probability is {save_probability:.2%}, at or above the "
                f"{threshold:.2%} threshold (zone rank #{int(zone_stats['Priority_Rank'])})."
            )

        st.caption(
            "These location-based predictions do not account for individual goalie "
            "ability or shot speed."
        )

        fig, ax = plt.subplots(figsize=(8, 2.2))
        save_bar = ax.barh([0], [save_probability], color="#4C78A8")
        goal_bar = ax.barh([0], [goal_probability], left=[save_probability], color="#E45756")
        threshold_line = ax.axvline(
            threshold, color="black", linestyle="--", linewidth=1.5
        )
        ax.set_xlim(0, 1)
        ax.set_yticks([0])
        ax.set_yticklabels(["Shot outcome probability"])
        ax.set_xlabel("Probability")
        ax.legend(
            [save_bar, goal_bar, threshold_line],
            [
                "Save probability",
                "Goal probability",
                f"Decision threshold ({threshold:.2%})",
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.38),
            ncol=3,
            frameon=False,
        )
        fig.subplots_adjust(bottom=0.42)
        st.pyplot(fig)


with performance_tab:
    st.subheader("Model and threshold analysis")

    baseline_row = model_comparison.loc[
        model_comparison["Model"] == "Baseline (Prior)"
    ].iloc[0]
    logistic_row = model_comparison.loc[
        model_comparison["Model"] == "Logistic Regression"
    ].iloc[0]

    roc_col1, roc_col2, cost_col1, cost_col2, cost_diff_col = st.columns(5)
    roc_col1.metric("Baseline ROC AUC", f"{baseline_row['ROC AUC']:.3f}")
    roc_col2.metric("Logistic ROC AUC", f"{logistic_row['ROC AUC']:.3f}")

    baseline_cost_row = cost_comparison.loc[
        cost_comparison["Model"] == "Baseline (Prior)"
    ].iloc[0]
    logistic_cost_row = cost_comparison.loc[
        cost_comparison["Model"] == "Logistic Regression"
    ].iloc[0]
    baseline_cost = float(baseline_cost_row["Cost per 100 Shots"])
    logistic_cost = float(logistic_cost_row["Cost per 100 Shots"])
    cost_difference = logistic_cost - baseline_cost

    cost_col1.metric("Baseline cost / 100", f"{baseline_cost:.2f}")
    cost_col2.metric("Model Cost / 100", f"{logistic_cost:.2f}")
    cost_diff_col.metric(
        "Cost difference",
        f"{cost_difference:+.2f}",
        delta=f"{cost_difference:+.2f} vs baseline",
        delta_color="inverse",
    )

    st.caption(
        "Accuracy values in the model comparison use a common 0.50 classification "
        "threshold. Higher accuracy and ROC AUC are better; lower Brier score is better."
    )

    metric_col, cost_table_col = st.columns(2)
    with metric_col:
        st.markdown("### Test model comparison")
        display_model = model_comparison.copy()
        display_model[["Accuracy", "ROC AUC", "Brier Score"]] = display_model[
            ["Accuracy", "ROC AUC", "Brier Score"]
        ].round(3)
        st.dataframe(display_model, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(7, 4))
        metrics = ["Accuracy", "ROC AUC", "Brier Score"]
        x = np.arange(len(model_comparison))
        width = 0.25
        colors = ["#4C78A8", "#F2CF5B", "#54A24B"]
        for i, metric in enumerate(metrics):
            ax.bar(
                x + (i - 1) * width,
                model_comparison[metric],
                width,
                label=metric,
                color=colors[i],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(model_comparison["Model"], rotation=20, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title("2021 test performance")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)

    with cost_table_col:
        st.markdown("### Cost by model at validation-selected thresholds")
        display_cost = cost_comparison.copy()
        display_cost[["Accuracy", "Total Cost", "Cost per 100 Shots"]] = display_cost[
            ["Accuracy", "Total Cost", "Cost per 100 Shots"]
        ].round(3)
        st.dataframe(display_cost, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(
            data=cost_comparison,
            x="Model",
            y="Cost per 100 Shots",
            hue="Model",
            legend=False,
            ax=ax,
            palette="Blues",
        )
        ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
        ax.set_title("Lower cost is better")
        fig.tight_layout()
        st.pyplot(fig)

    st.markdown("### Assumed coaching decision costs")
    st.write(
        "False positives are goals incorrectly classified as saves and have an "
        "assumed cost of 3. False negatives are saves incorrectly classified as "
        "goals and have an assumed cost of 1. These are assumed coaching decision "
        "units, not dollar amounts."
    )

    selected_threshold = st.slider(
        "Explore a save probability threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.65,
        step=0.05,
        format="%.2f",
    )

    threshold_matches = threshold_analysis.loc[
        np.isclose(threshold_analysis["Threshold"], selected_threshold, atol=1e-8)
    ]
    if threshold_matches.empty:
        st.error("No matching threshold result was found.")
    else:
        threshold_row = threshold_matches.iloc[0]

        tn = int(threshold_row["True Negatives"])
        fp = int(threshold_row["False Positives"])
        fn = int(threshold_row["False Negatives"])
        tp = int(threshold_row["True Positives"])
        threshold_accuracy = float(threshold_row["Accuracy"])
        threshold_total_cost = float(threshold_row["Total Cost"])
        threshold_cost_per_100 = float(threshold_row["Cost per 100 Shots"])

        matrix_col, metrics_col = st.columns([1.4, 1])
        with matrix_col:
            st.markdown("### Dynamic confusion matrix")
            confusion = np.array([[tn, fp], [fn, tp]])
            fig, ax = plt.subplots(figsize=(6, 4.5))
            sns.heatmap(
                confusion,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Predicted Goal", "Predicted Save"],
                yticklabels=["Actual Goal", "Actual Save"],
                ax=ax,
            )
            ax.set_xlabel("Predicted outcome")
            ax.set_ylabel("Actual outcome")
            ax.set_title(f"Threshold {selected_threshold:.2f}")
            fig.tight_layout()
            st.pyplot(fig)

        with metrics_col:
            st.markdown("### Selected threshold metrics")
            metric_a, metric_b = st.columns(2)
            metric_a.metric("Accuracy", f"{threshold_accuracy:.1%}")
            metric_b.metric("False positives", fp)
            metric_c, metric_d = st.columns(2)
            metric_c.metric("False negatives", fn)
            metric_d.metric("Total cost", f"{threshold_total_cost:,.0f}")
            metric_e, metric_f = st.columns(2)
            metric_e.metric("Cost / 100 shots", f"{threshold_cost_per_100:.2f}")
            threshold_cost_difference = threshold_cost_per_100 - baseline_cost
            metric_f.metric(
                "Difference vs baseline",
                f"{threshold_cost_difference:+.2f}",
                delta=f"{threshold_cost_difference:+.2f} vs baseline",
                delta_color="inverse",
            )

        additional_attention_count = tn + fn
        additional_attention_pct = additional_attention_count / testing_shots

        if threshold_cost_per_100 < baseline_cost:
            cost_comparison_sentence = (
                f"lower by {baseline_cost - threshold_cost_per_100:.2f} than"
            )
        elif threshold_cost_per_100 > baseline_cost:
            cost_comparison_sentence = (
                f"higher by {threshold_cost_per_100 - baseline_cost:.2f} than"
            )
        else:
            cost_comparison_sentence = "equal to"

        st.info(
            f"At threshold {selected_threshold:.2f}, shots below the threshold receive "
            f"additional training attention. This threshold produces {additional_attention_count:,} "
            f"shots ({additional_attention_pct:.1%} of testing shots) receiving additional attention, "
            f"with cost per 100 shots {threshold_cost_per_100:.2f}, {cost_comparison_sentence} the "
            f"fixed baseline cost of {baseline_cost:.2f}."
        )

    threshold_col, zone_col = st.columns(2)
    with threshold_col:
        st.markdown("### Threshold cost analysis")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(
            threshold_analysis["Threshold"],
            threshold_analysis["Cost per 100 Shots"],
            marker="o",
            label="Threshold cost",
        )
        ax.axhline(
            baseline_cost,
            color="#7F7F7F",
            linestyle=":",
            linewidth=2,
            label=f"Fixed baseline cost {baseline_cost:.2f}",
        )
        ax.axvline(
            selected_threshold,
            color="#2ca02c",
            linestyle="-",
            linewidth=2,
            label=f"Interactive threshold {selected_threshold:.2f}",
        )
        ax.axvline(
            metadata["selected_threshold"],
            color="#E45756",
            linestyle="--",
            linewidth=2,
            label=f"Official threshold {metadata['selected_threshold']:.2f}",
        )
        ax.set_xlabel("Save probability threshold")
        ax.set_ylabel("Cost per 100 shots")
        ax.set_title("Testing cost by threshold")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)

    with zone_col:
        st.markdown("### Test accuracy by shooting zone")
        zone_matrix = zone_performance.pivot(
            index="range_zone",
            columns="side_zone",
            values="Accuracy",
        ).reindex(index=["Inside", "Mid-range", "Outside"])
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.heatmap(zone_matrix, annot=True, fmt=".1%", cmap="Blues", ax=ax)
        ax.set_xlabel("Side zone")
        ax.set_ylabel("Range zone")
        ax.set_title("2021 Test Accuracy at Official Threshold 0.65")
        fig.tight_layout()
        st.pyplot(fig)

    st.caption(
        "The threshold slider is for exploratory analysis only. It does not change "
        "the saved model or replace the original validation-selected 0.65 threshold."
    )

    st.divider()
    st.subheader("Model Limitations and Responsible Use")

    lowest_accuracy_zone = zone_performance.loc[zone_performance["Accuracy"].idxmin()]
    highest_brier_zone = zone_performance.loc[zone_performance["Brier Score"].idxmax()]
    limitations_col, brier_col = st.columns(2)

    with limitations_col:
        st.metric(
            "Lowest test accuracy",
            f"{lowest_accuracy_zone['Accuracy']:.1%}",
            help=(
                f"{lowest_accuracy_zone['range_zone']} / "
                f"{lowest_accuracy_zone['side_zone']}"
            ),
        )
        st.caption(
            f"{lowest_accuracy_zone['range_zone']} / "
            f"{lowest_accuracy_zone['side_zone']} "
            f"(n={int(lowest_accuracy_zone['Shot Count'])} shots)"
        )

    with brier_col:
        st.metric(
            "Highest test Brier score",
            f"{highest_brier_zone['Brier Score']:.4f}",
            help=(
                f"{highest_brier_zone['range_zone']} / "
                f"{highest_brier_zone['side_zone']}"
            ),
        )
        st.caption(
            f"{highest_brier_zone['range_zone']} / "
            f"{highest_brier_zone['side_zone']} "
            f"(n={int(highest_brier_zone['Shot Count'])} shots; lower Brier scores "
            "are better)"
        )

    distance_range = metadata["feature_ranges"]["distance_yards"]
    angle_range = metadata["feature_ranges"]["angle_degrees"]
    st.markdown(
        f"**Supported input ranges:** distance "
        f"{distance_range['min']:.2f}–{distance_range['max']:.2f} yards; signed "
        f"angle {angle_range['min']:.2f}°–{angle_range['max']:.2f}°."
    )

    st.warning(
        f"At its selected threshold of {metadata['selected_threshold']:.2f}, "
        f"logistic regression's testing cost was {logistic_cost:.2f} per 100 shots, "
        f"compared with {baseline_cost:.2f} for the baseline. The selected model "
        "did not outperform the baseline in testing cost."
    )

    st.markdown(
        """
        - Removing signed angle changed validation ROC AUC only slightly (0.6062
          with distance and angle versus 0.6060 with distance alone), while the
          rounded Brier score remained 0.2425. In this analysis, distance
          contributed more predictive value than signed angle.
        - The model uses location only. It does not include shot speed, shooter
          movement, screens, or individual goalie ability.
        - The 2019–2021 PLL data may not represent current playing conditions.
        - Do not use this model to evaluate or rank individual goalies. Training
          priority scores describe historical zone frequency and estimated
          difficulty; they do not guarantee improvements in goalie performance.
        - Use the results alongside historical shot frequency, individual goalie
          assessments, and coaching judgment—not as a replacement for them.
        - Future improvements could include newer shot data and additional shot
          characteristics such as shot speed, shooter movement, and screens.
        """
    )
