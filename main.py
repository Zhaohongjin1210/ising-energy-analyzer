
import json, csv
from pathlib import Path
import numpy as np
import itertools

path = Path("ising_project")


def load_config(file_address):
    with open(file_address, "r", encoding="utf-8") as f:
        config = json.load(f)

        N = config["N"]
        J = config["J"]
        h = config["h"]

        # ★ 修改1：检查 N 是否为正整数
        if type(N) is not int or N <= 0:
            raise ValueError("N must be a positive integer")

        J = np.array(J, dtype=float)
        h = np.array(h, dtype=float)

        if J.shape != (N, N):
            raise ValueError("J must be N by N")

        if h.shape != (N,):
            raise ValueError("h must be N long")

        if not np.all(np.isfinite(J)) or not np.all(np.isfinite(h)):
            raise ValueError("J and h must contain finite numbers")

        if not np.allclose(J, J.T):
            raise ValueError("J must be symmetric")

        # ★ 修改2：用 np.diag() 检查对角线
        if not np.allclose(np.diag(J), 0):
            raise ValueError("J diagonal must be zero")

    return N, J, h


def load_states(file_address, N):
    with open(file_address, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)

        # ★ 修改3：使用 reader 读取表头
        header = next(reader, None)

        if header is None:
            raise ValueError("CSV file is empty")

        if len(header) != N:
            raise ValueError("header must have N columns")

        states = []

        for state in reader:
            if not state or all(x.strip() == "" for x in state):
                continue

            if len(state) != N:
                raise ValueError("state must be N long")

            for i in range(N):
                state[i] = int(state[i])

                if state[i] not in [-1, 1]:
                    raise ValueError("state must be -1 or 1")

            # ★ 修改4：检查完毕后再添加到 states
            states.append(state)

        if not states:
            raise ValueError("文件中没有自旋状态数据")

        # ★ 修改5：自旋状态使用整数类型
        states = np.array(states, dtype=int)

    return states


def calculate_energy_pairwise(s, J, h):
    energy = 0

    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            energy += J[i, j] * s[i] * s[j]

        energy += h[i] * s[i]

    return float(-energy)


def calculate_energy_matrix(s, J, h):
    energy = -0.5 * (s.T @ J @ s) - h.T @ s

    return float(energy)


def validate_model(s, J, h):
    energy_pairwise = calculate_energy_pairwise(s, J, h)
    energy_matrix = calculate_energy_matrix(s, J, h)

    if not np.allclose(energy_pairwise, energy_matrix):
        raise ValueError("pairwise energy and matrix energy do not match")
    else:
        return energy_pairwise


def enumerate_all_states(N):
    states = []

    for state in itertools.product([-1, 1], repeat=N):
        states.append(state)

    states = np.array(states, dtype=int)

    return states


def search_ground_states(J, h):

    # ★ 修改6：不再使用外部全局变量 N
    # 直接从 J 的形状获取自旋数量
    N = J.shape[0]

    states = enumerate_all_states(N)

    energies = []

    for state in states:
        try:
            energies.append(validate_model(state, J, h))
        except ValueError as e:
            print(e)
            raise

    min_energy = min(energies)

    ground_states = []

    for state, energy in zip(states, energies):

        # ★ 修改7：使用 np.isclose() 比较浮点数
        if np.isclose(energy, min_energy, rtol=1e-9, atol=1e-12):
            ground_states.append(state)

    return min_energy, ground_states


# ==================================================
# 以下是程序执行部分
# ==================================================

try:
    # ★ 修改8：只读取一次配置文件
    N, J, h = load_config("config.json")

    states = load_states("data/states.csv", N)

except (OSError, ValueError, KeyError, TypeError) as e:
    raise SystemExit(f"输入文件读取失败：{e}") from e


# 计算实验状态能量
energies = []

for state in states:
    try:
        energies.append(validate_model(state, J, h))
    except ValueError as e:
        print(e)
        raise


print("实验状态能量：", energies)


# 保存 results.csv

headers = []

for i in range(N):
    headers.append(f"s{i}")

headers.append("energy")

# ★ 修改9：自动创建 output 文件夹
output_dir = Path("output")
output_dir.mkdir(parents=True, exist_ok=True)

with open(output_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(headers)

    list_states = states.tolist()

    for state, energy in zip(list_states, energies):
        row = state + [energy]
        writer.writerow(row)


# 保存 summary.json

summary = {
    "count": len(energies),
    "min_energy": min(energies),
    "max_energy": max(energies),

    # ★ 修改10：统一字段名称
    "mean_energy": sum(energies) / len(energies),
    "std_energy": float(np.std(energies))
}

with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)


# 搜索最低能量状态

min_energy, ground_states = search_ground_states(J, h)

print("最低能量：", min_energy)
print("最低能量状态：", ground_states)
