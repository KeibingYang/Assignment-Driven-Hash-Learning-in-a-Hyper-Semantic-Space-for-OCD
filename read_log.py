import numpy as np


def summarize_log(path, top_k=5):
    with open(path, "r") as f:
        content = f.readlines()

    best = []
    all_1 = old_1 = new_1 = all_2 = old_2 = new_2 = None

    for i, line in enumerate(content):
        if "model_best" in line:
            x = content[i - 13].replace("\n", "")
            x = x.split("Unlabelled_v1: All ")[1]
            all_1, x = x.split(" | Old ")
            old_1, new_1 = x.split(" | New ")

            x = content[i - 12].replace("\n", "")
            x = x.split("Unlabelled_v2: All ")[1]
            all_2, x = x.split(" | Old ")
            old_2, new_2 = x.split(" | New ")

        if "Epoch 99, Test ACC_v2:" in line and all_1 is not None:
            best.append([
                float(all_1), float(old_1), float(new_1),
                float(all_2), float(old_2), float(new_2)
            ])

    if not best:
        raise ValueError("No matching log entries were found.")

    best = np.mean(best[:top_k], 0) * 100
    return {
        'v1_all': best[0],
        'v1_old': best[1],
        'v1_new': best[2],
        'v2_all': best[3],
        'v2_old': best[4],
        'v2_new': best[5],
    }


if __name__ == '__main__':
    raise SystemExit('Please provide a log path and call summarize_log() from your own script.')
