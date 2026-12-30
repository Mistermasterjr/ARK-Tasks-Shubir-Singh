import cv2
import numpy as np
import matplotlib.pyplot as plt


def my_lucas_kanade(prev_gray, next_gray, points, win_size=21, max_iter=10):
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float32)

    I1 = prev_gray.astype(np.float32) / 255.0
    I2 = next_gray.astype(np.float32) / 255.0

    Ix = cv2.Sobel(I1, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    Iy = cv2.Sobel(I1, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    half_w = win_size // 2
    h, w = I1.shape
    new_points = []

    for x, y in points:
        cx, cy = int(round(x)), int(round(y))
        if cx - half_w < 0 or cx + half_w >= w or cy - half_w < 0 or cy + half_w >= h:
            new_points.append([x, y])
            continue

        patch_I1 = cv2.getRectSubPix(I1, (win_size, win_size), (float(x), float(y)))
        patch_Ix = cv2.getRectSubPix(Ix, (win_size, win_size), (float(x), float(y))).flatten()
        patch_Iy = cv2.getRectSubPix(Iy, (win_size, win_size), (float(x), float(y))).flatten()

        A = np.column_stack((patch_Ix, patch_Iy))
        pinv_A = np.linalg.pinv(A)

        u, v = 0.0, 0.0
        for _ in range(max_iter):
            patch_I2 = cv2.getRectSubPix(I2, (win_size, win_size), (float(x + u), float(y + v)))
            b = -(patch_I2 - patch_I1).flatten()
            du, dv = pinv_A @ b
            u += du
            v += dv
            if abs(du) < 0.05 and abs(dv) < 0.05:
                break

        new_points.append([x + u, y + v])

    return np.array(new_points, dtype=np.float32)


def run_sparse_optical_flow(video_path="Optical Flow Task.mp4"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter("flow vectors.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    ret, prev_frame = cap.read()
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    p0 = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=150, qualityLevel=0.05, minDistance=7, blockSize=7
    ).reshape(-1, 2)
    p0 = np.array(
        [[x, y] for x, y in p0 if not (x < w * 0.25 and y < h * 0.15) and not (x > w * 0.8 and y > h * 0.85)],
        dtype=np.float32,
    )

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p1 = my_lucas_kanade(prev_gray, curr_gray, p0, win_size=21, max_iter=5)

        for (x0, y0), (x1, y1) in zip(p0, p1):
            u, v = x1 - x0, y1 - y0
            cv2.circle(frame, (int(x1), int(y1)), 3, (0, 255, 0), -1)
            cv2.arrowedLine(
                frame, (int(x0), int(y0)), (int(x0 + 3 * u), int(y0 + 3 * v)), (0, 0, 255), 2, tipLength=0.3
            )

        if frame_count == int(3.0 * fps):
            cv2.imwrite("flow_vectors_sample.png", frame)

        out.write(frame)
        prev_gray = curr_gray.copy()
        p0 = p1

    cap.release()
    out.release()
    print("Stage 1 complete: saved flow vectors.mp4 and flow_vectors_sample.png")


def detect_subjects(gray, is_wide_lake=False):
    h, w = gray.shape
    mask = np.zeros_like(gray)

    if is_wide_lake:
        band = np.zeros_like(gray)
        band[int(h * 0.73):int(h * 0.80), int(w * 0.06):int(w * 0.94)] = 255
        dark_bodies = (gray < 115).astype(np.uint8) * 255
        mask = cv2.bitwise_and(band, dark_bodies)
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=1)
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=80, qualityLevel=0.01, minDistance=2, blockSize=5, mask=mask)
    else:
        mask[:, :] = 255
        mask[:int(h * 0.16), :int(w * 0.28)] = 0
        mask[int(h * 0.85):, int(w * 0.78):] = 0
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=150, qualityLevel=0.04, minDistance=5, blockSize=5, mask=mask)

    if pts is None:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    pts = pts.reshape(-1, 2)

    p_left = pts[pts[:, 0] < w / 2]
    p_right = pts[pts[:, 0] >= w / 2]
    return p_left, p_right


def run_subject_trajectories(video_path="Optical Flow Task.mp4"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter("trajectories.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    ret, prev_frame = cap.read()
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    p_left, p_right = detect_subjects(prev_gray, is_wide_lake=False)
    all_traj_left = [[np.median(p_left, axis=0)]]
    all_traj_right = [[np.median(p_right, axis=0)]]

    frame_idx = 0
    wide_lake_started = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        curr_time = frame_idx / fps
        is_wide_lake = curr_time >= 4.8

        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_diff = np.mean(np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32)))

        if (not wide_lake_started and frame_diff > 25.0) or (is_wide_lake and not wide_lake_started and frame_diff > 18.0):
            if is_wide_lake:
                wide_lake_started = True
            p_left, p_right = detect_subjects(curr_gray, is_wide_lake=is_wide_lake)
            all_traj_left.append([np.median(p_left, axis=0)] if len(p_left) > 0 else [])
            all_traj_right.append([np.median(p_right, axis=0)] if len(p_right) > 0 else [])
            prev_gray = curr_gray.copy()
            continue

        win = 21 if is_wide_lake else 15
        p_left = my_lucas_kanade(prev_gray, curr_gray, p_left, win_size=win, max_iter=10)
        p_right = my_lucas_kanade(prev_gray, curr_gray, p_right, win_size=win, max_iter=10)

        if len(p_left) > 0:
            all_traj_left[-1].append(np.median(p_left, axis=0))
        if len(p_right) > 0:
            all_traj_right[-1].append(np.median(p_right, axis=0))

        for x, y in p_left:
            cv2.circle(frame, (int(x), int(y)), 3, (255, 100, 0), -1)
        for i in range(1, len(all_traj_left[-1])):
            cv2.line(
                frame, tuple(all_traj_left[-1][i - 1].astype(int)), tuple(all_traj_left[-1][i].astype(int)), (255, 0, 0), 3
            )

        for x, y in p_right:
            cv2.circle(frame, (int(x), int(y)), 3, (0, 220, 255), -1)
        for i in range(1, len(all_traj_right[-1])):
            cv2.line(
                frame,
                tuple(all_traj_right[-1][i - 1].astype(int)),
                tuple(all_traj_right[-1][i].astype(int)),
                (0, 255, 255),
                3,
            )

        out.write(frame)
        prev_gray = curr_gray.copy()

    cap.release()
    out.release()

    traj_l = np.array(all_traj_left[-1])
    traj_r = np.array(all_traj_right[-1])
    np.save("charge_left.npy", traj_l)
    np.save("charge_right.npy", traj_r)
    print(f"Stage 2 complete: saved trajectories.mp4 ({len(traj_l)} sprint frames)")
    return traj_l, traj_r


def run_collision_prediction(traj_l, traj_r, video_path="Optical Flow Task.mp4"):
    traj_l = traj_l[15:]
    traj_r = traj_r[15:]

    n_fit = max(5, int(len(traj_l) * 0.65))
    t_fit = np.arange(n_fit)

    vx_l, x0_l = np.polyfit(t_fit, traj_l[:n_fit, 0], 1)
    vy_l, y0_l = np.polyfit(t_fit, traj_l[:n_fit, 1], 1)
    vx_r, x0_r = np.polyfit(t_fit, traj_r[:n_fit, 0], 1)
    vy_r, y0_r = np.polyfit(t_fit, traj_r[:n_fit, 1], 1)

    t_future = np.linspace(0, 150, 1500)
    pred_l = np.column_stack((vx_l * t_future + x0_l, vy_l * t_future + y0_l))
    pred_r = np.column_stack((vx_r * t_future + x0_r, vy_r * t_future + y0_r))

    dists = np.linalg.norm(pred_l - pred_r, axis=1)
    best_idx = int(np.argmin(dists))
    t_col = t_future[best_idx]
    col_pt = 0.5 * (pred_l[best_idx] + pred_r[best_idx])
    x_col, y_col = col_pt[0], col_pt[1]

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 4)
    ret, clash_frame = cap.read()
    cap.release()

    if ret:
        for i in range(1, len(traj_l)):
            cv2.line(clash_frame, tuple(traj_l[i - 1].astype(int)), tuple(traj_l[i].astype(int)), (255, 0, 0), 3)
        for i in range(1, len(traj_r)):
            cv2.line(clash_frame, tuple(traj_r[i - 1].astype(int)), tuple(traj_r[i].astype(int)), (0, 255, 255), 3)

        cx, cy = int(round(x_col)), int(round(y_col))
        cv2.line(clash_frame, tuple(traj_l[-1].astype(int)), (cx, cy), (255, 255, 0), 2)
        cv2.line(clash_frame, tuple(traj_r[-1].astype(int)), (cx, cy), (255, 0, 255), 2)

        cv2.circle(clash_frame, (cx, cy), 20, (0, 0, 255), 3)
        cv2.line(clash_frame, (cx - 28, cy), (cx + 28, cy), (0, 0, 255), 2)
        cv2.line(clash_frame, (cx, cy - 28), (cx, cy + 28), (0, 0, 255), 2)
        cv2.putText(
            clash_frame,
            f"Predicted Collision ({cx}, {cy})",
            (max(10, cx - 130), max(30, cy - 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )
        cv2.imwrite("day2_collision_frame.png", clash_frame)

    plt.figure(figsize=(10, 5))
    if ret:
        plt.imshow(cv2.cvtColor(clash_frame, cv2.COLOR_BGR2RGB), alpha=0.6)

    plt.plot(traj_l[:, 0], traj_l[:, 1], "b-o", markersize=3, zorder=3, label="Sasuke Tracked Path")
    plt.plot(traj_r[:, 0], traj_r[:, 1], "y-o", markersize=3, zorder=3, label="Naruto Tracked Path")
    plt.plot(
        pred_l[: best_idx + 1, 0],
        pred_l[: best_idx + 1, 1],
        color="cyan",
        linestyle="--",
        linewidth=2.5,
        zorder=4,
        label="Sasuke Linear Prediction",
    )
    plt.plot(
        pred_r[: best_idx + 1, 0],
        pred_r[: best_idx + 1, 1],
        color="magenta",
        linestyle="--",
        linewidth=2.5,
        zorder=4,
        label="Naruto Linear Prediction",
    )
    plt.scatter(
        [x_col], [y_col], color="red", s=200, marker="X", zorder=5, label=f"Predicted Collision ({x_col:.0f}, {y_col:.0f})"
    )
    plt.title("Task B.2 & B.3: Trajectory Tracking & Collision Point Prediction")
    plt.xlabel("X Position (pixels)")
    plt.ylabel("Y Position (pixels)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("collision plot.png", dpi=200)
    plt.close()
    print(f"Stage 3 complete: predicted collision at frame +{t_col:.1f} -> ({x_col:.1f}, {y_col:.1f})")


def run_feature_mapping(video_path="Optical Flow Task.mp4"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    start_frame = int(3.2 * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    _, img1 = cap.read()

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame + 6)
    _, img2 = cap.read()
    cap.release()

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    h, w = gray1.shape
    mask = np.ones_like(gray1) * 255
    mask[:int(h * 0.16), :int(w * 0.28)] = 0
    mask[int(h * 0.85):, int(w * 0.78):] = 0

    orb = cv2.ORB_create(nfeatures=500)
    kp1, des1 = orb.detectAndCompute(gray1, mask)
    kp2, des2 = orb.detectAndCompute(gray2, mask)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)

    matched_img = cv2.drawMatches(
        img1, kp1, img2, kp2, matches[:35], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    cv2.imwrite("feature mapping.png", matched_img)
    print(f"Stage 4 complete: {len(kp1)} & {len(kp2)} keypoints, {len(matches)} matches -> saved feature mapping.png")


def main():
    video_file = "Optical Flow Task.mp4"
    run_sparse_optical_flow(video_file)
    traj_l, traj_r = run_subject_trajectories(video_file)
    run_collision_prediction(traj_l, traj_r, video_file)
    run_feature_mapping(video_file)


if __name__ == "__main__":
    main()
