import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def clean_and_interpolate(
    df: pd.DataFrame,
    max_gap: int = 7,
    max_speed_px_per_frame: float = 55.0,
    min_isolated_score: float = 1.5,
) -> pd.DataFrame:
    out = df.sort_values("frame").reset_index(drop=True).copy()
    out["source"] = np.where(
        (out["visible"] == 1) & out["x"].notna() & out["y"].notna(),
        "raw",
        "none",
    )

    # 1. Filtrer les détections isolées de très faible score (ex. flashs parasites)
    raw_idx = out.index[out["source"] == "raw"].tolist()
    for i in raw_idx:
        prev_frame = out.loc[i - 1, "frame"] if i > 0 else -10**9
        next_frame = out.loc[i + 1, "frame"] if i + 1 < len(out) else 10**9
        curr_frame = out.loc[i, "frame"]
        is_isolated = (curr_frame - prev_frame > 1) and (next_frame - curr_frame > 1)
        if is_isolated and "score" in out.columns and out.loc[i, "score"] < min_isolated_score:
            out.loc[i, "source"] = "rejected"

    # 2. Rejeter les sauts de vitesse impossibles entre détections consécutives
    kept_mask = np.ones(len(out), dtype=bool)
    while True:
        valid_indices = out.index[(out["source"] == "raw") & kept_mask].tolist()
        removed_any = False
        for k in range(1, len(valid_indices)):
            idx_prev = valid_indices[k - 1]
            idx_curr = valid_indices[k]
            dt = max(1, int(out.loc[idx_curr, "frame"] - out.loc[idx_prev, "frame"]))
            dist = float(
                np.hypot(
                    out.loc[idx_curr, "x"] - out.loc[idx_prev, "x"],
                    out.loc[idx_curr, "y"] - out.loc[idx_prev, "y"],
                )
            )
            speed = dist / dt
            if speed > max_speed_px_per_frame:
                # Si le point courant est isolé ou a un score plus faible que le précédent, on l'écarte
                score_curr = out.loc[idx_curr, "score"] if "score" in out.columns else 0.0
                score_prev = out.loc[idx_prev, "score"] if "score" in out.columns else 0.0
                drop_idx = idx_curr if (score_curr <= score_prev or dt <= 3) else idx_prev
                kept_mask[drop_idx] = False
                out.loc[drop_idx, "source"] = "rejected"
                removed_any = True
                break
        if not removed_any:
            break

    # Marquer les points valides conservés
    out["x_clean"] = np.where(out["source"] == "raw", out["x"], np.nan)
    out["y_clean"] = np.where(out["source"] == "raw", out["y"], np.nan)

    # 3. Interpolation sélective des trous courts (gap <= max_gap frames)
    valid_idx = out.index[out["source"] == "raw"].tolist()
    for k in range(len(valid_idx) - 1):
        i0 = valid_idx[k]
        i1 = valid_idx[k + 1]
        gap_frames = int(out.loc[i1, "frame"] - out.loc[i0, "frame"]) - 1
        if 1 <= gap_frames <= max_gap:
            f0, f1 = out.loc[i0, "frame"], out.loc[i1, "frame"]
            x0, y0 = out.loc[i0, "x_clean"], out.loc[i0, "y_clean"]
            x1, y1 = out.loc[i1, "x_clean"], out.loc[i1, "y_clean"]
            for m in range(i0 + 1, i1):
                fm = out.loc[m, "frame"]
                t = (fm - f0) / (f1 - f0)
                out.loc[m, "x_clean"] = x0 + t * (x1 - x0)
                out.loc[m, "y_clean"] = y0 + t * (y1 - y0)
                out.loc[m, "source"] = "interp"

    out["x_out"] = out["x_clean"].round(2)
    out["y_out"] = out["y_clean"].round(2)
    out["visible_out"] = np.where(out["x_out"].notna() & out["y_out"].notna(), 1, 0)
    return out


def render_test_overlay(
    video_path: Path,
    df_clean: pd.DataFrame,
    out_video_path: Path,
    start_frame: int,
    end_frame: int,
    trail_len: int = 12,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la vidéo : {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_f = max(0, start_frame)
    end_f = min(total_frames - 1, end_frame)
    if end_f < start_f:
        cap.release()
        raise ValueError(f"Plage de frames invalide : {start_frame}..{end_frame}")

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

    df_indexed = df_clean.set_index("frame")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    history = []  # liste de tuples (frame_idx, x, y, src)
    current_f = start_f

    while current_f <= end_f:
        ok, frame = cap.read()
        if not ok:
            break

        if current_f in df_indexed.index:
            row = df_indexed.loc[current_f]
            if int(row["visible_out"]) == 1:
                x_val = float(row["x_out"])
                y_val = float(row["y_out"])
                src_val = str(row["source"])
                history.append((current_f, x_val, y_val, src_val))
            else:
                src_val = "none"
        else:
            src_val = "none"

        # Garder uniquement l'historique récent dans la fenêtre
        history = [
            item for item in history if (current_f - item[0]) <= trail_len and item[0] >= start_f
        ]

        # Dessiner la traînée récente
        for idx in range(1, len(history)):
            _, x_a, y_a, _ = history[idx - 1]
            _, x_b, y_b, src_b = history[idx]
            pt_a = (int(round(x_a)), int(round(y_a)))
            pt_b = (int(round(x_b)), int(round(y_b)))
            line_color = (0, 220, 255) if src_b == "interp" else (0, 255, 0)
            cv2.line(frame, pt_a, pt_b, line_color, 2)

        # Dessiner le point courant s'il est visible
        if history and history[-1][0] == current_f:
            _, x_cur, y_cur, src_cur = history[-1]
            pt_cur = (int(round(x_cur)), int(round(y_cur)))
            # Vert = détection brute validée | Jaune/Cyan = interpolé
            dot_color = (0, 255, 255) if src_cur == "interp" else (0, 0, 255)
            cv2.circle(frame, pt_cur, 7, dot_color, 2)
            cv2.circle(frame, pt_cur, 2, dot_color, -1)

        hud = f"Frame {current_f} [{start_f}..{end_f}] | src={src_val}"
        cv2.putText(frame, hud, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        writer.write(frame)
        current_f += 1

    cap.release()
    writer.release()
    print(f"Vidéo test générée : {out_video_path} (frames {start_f}..{end_f})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nettoie et interpole video7_ball.csv puis génère une vidéo overlay de test."
    )
    parser.add_argument("--csv", type=Path, default=Path("test_13s_start0/video7_ball.csv"))
    parser.add_argument("--video", type=Path, default=Path("video7.mp4"))
    parser.add_argument("--out-csv", type=Path, default=Path("test_13s_start0/video7_ball_clean.csv"))
    parser.add_argument("--out-video", type=Path, default=Path("test_13s_start0/test_overlay_170_200.mp4"))
    parser.add_argument("--start-frame", type=int, default=170)
    parser.add_argument("--end-frame", type=int, default=200)
    parser.add_argument("--max-gap", type=int, default=7)
    parser.add_argument("--max-speed", type=float, default=55.0)
    parser.add_argument("--min-isolated-score", type=float, default=1.5)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df_clean = clean_and_interpolate(
        df,
        max_gap=args.max_gap,
        max_speed_px_per_frame=args.max_speed,
        min_isolated_score=args.min_isolated_score,
    )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_clean[["frame", "x_out", "y_out", "visible_out", "score", "source"]].rename(
        columns={"x_out": "x", "y_out": "y", "visible_out": "visible"}
    ).to_csv(args.out_csv, index=False)

    print("Résumé nettoyage & interpolation :")
    print(df_clean["source"].value_counts().to_string())
    print(f"CSV propre sauvegardé : {args.out_csv}")

    render_test_overlay(
        video_path=args.video,
        df_clean=df_clean,
        out_video_path=args.out_video,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
    )


if __name__ == "__main__":
    main()