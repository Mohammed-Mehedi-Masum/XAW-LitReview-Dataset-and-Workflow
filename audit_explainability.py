"""Reproducible criterion-level structural audit of 50 stratified GPT-5-mini explanations."""
import os
import re
import pandas as pd


def main():
    gt_path = "Dataset Annotated by the First Author.csv"
    pred_path = os.path.join("experiments", "Experiment_results_0.60_gpt5.5mini - Sheet1.csv")

    gt_df = pd.read_csv(gt_path)
    gt_map = gt_df.set_index("hw")["decision"].str.strip().str.capitalize()

    g60 = pd.read_csv(pred_path)
    g60["ground_truth"] = g60["hw"].map(gt_map)
    g60["ai_decision"] = g60["ai_proposed_decision"].str.strip().str.capitalize()

    inc_df = g60[g60["ground_truth"] == "Include"].sample(n=25, random_state=42)
    exc_df = g60[g60["ground_truth"] == "Exclude"].sample(n=25, random_state=42)
    sample50 = pd.concat([inc_df, exc_df]).sort_values("hw").reset_index(drop=True)

    c1_pat = re.compile(
        r"\b(deep[\s-]?learning|machine[\s-]?learning|ml/dl|dl|neural|cnn|convolutional|"
        r"transformer|resnet|densenet|vit|dinov2|autoencoder|gan|svm|random forest|"
        r"classif\w*\s+model|pre-?trained|transfer learning|federated learning|ensemble|"
        r"attention|darknet|bilstm|reinforcement learning|quantum|lstm|unet|yolo|vgg|"
        r"mobilenet|efficientnet|inception|bert)\b",
        re.I,
    )
    c2_pat = re.compile(
        r"\b(medical[\s-]?imag|x-?ray|mri|\bmr\b|ct\b|computed tomography|ultrasound|"
        r"histopath|pathology|mammogra|fundus|retinal|dermatoscop|skin lesion|brain|chest|"
        r"lung|kidney|abdominal|urogram|radiograph|clinical imag|biomedical imag|endoscop|"
        r"oct\b|pet\b|diagnostic imag|lesion|tumor|cancer|covid|pneumonia|alzheimer|disease|"
        r"non-medical|satellite|remote sensing|robot|blockchain|non-imaging|biomedical)\b",
        re.I,
    )
    c3_pat = re.compile(
        r"\b(classif\w*|diagnos\w*|detect\w*|screen\w*|predict\w*|identif\w*|recogni\w*|"
        r"categoriz\w*|grading|staging)\b",
        re.I,
    )
    c4_pat = re.compile(
        r"\b(propos\w*|present\w*|method\w*|framework\w*|approach\w*|architectur\w*|"
        r"evaluat\w*|experiment\w*|comparative|survey\w*|review\w*|editorial\w*|overview\w*|"
        r"narrative|benchmark\w*|novel|develop\w*|introduc\w*|implement\w*)\b",
        re.I,
    )
    exc_cue_pat = re.compile(
        r"\b(not |no |does not|do not|lack|without|rather than|instead of|survey|review|"
        r"editorial|non-medical|outside|fails|doesn't|only|solely|focuses on|unrelated|nor )\b",
        re.I,
    )

    records = []
    for _, row in sample50.iterrows():
        txt = str(row["predicted_reason"]).strip()
        wc = len(txt.split())
        c1 = bool(c1_pat.search(txt))
        c2 = bool(c2_pat.search(txt))
        c3 = bool(c3_pat.search(txt))
        c4 = bool(c4_pat.search(txt))
        nc = int(c1) + int(c2) + int(c3) + int(c4)
        consistent = bool(exc_cue_pat.search(txt)) if row["ai_decision"] == "Exclude" else (nc >= 2)
        records.append(
            {
                "hw": row["hw"],
                "title": row["title"],
                "abstract": row["abstract"],
                "ground_truth": row["ground_truth"],
                "ai_decision": row["ai_decision"],
                "predicted_confidence": row["predicted_confidence"],
                "predicted_reason": txt,
                "word_count": wc,
                "references_C1": c1,
                "references_C2": c2,
                "references_C3": c3,
                "references_C4": c4,
                "criteria_count": nc,
                "directionally_consistent": consistent,
            }
        )

    out = pd.DataFrame(records)
    out.to_csv("explainability_sample_50.csv", index=False)
    print(f"Audited {len(out)} explanations: consistency={out['directionally_consistent'].mean()*100:.1f}%")


if __name__ == "__main__":
    main()