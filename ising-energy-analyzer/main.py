import json,csv
from pathlib import Path
import numpy as np




def calculate_energy_numpy (state):
    s = np.array(state,dtype=float)
    n = len(s)
    J = np.ones((n, n))-np.eye(n)
    local_field = J @ s
    pair_sum = s @ local_field
    energy = -0.5*pair_sum
    return float(energy)
print(Path("summary.json").resolve())
def load_states(path):
    with open(path,"r",encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader,None)
        if not header:
            raise ValueError("文件为空或缺少列名")
        states = []
        for row in reader:
            state = [int(s) for s in row]
            for value in state:
                if value not in [-1,1]:
                    raise ValueError("自旋只能是 -1 或 1")
            if len(state) != len(header):
                raise ValueError("当前行的自旋数量与列名数量不一致")
            states.append(state)
        if not states:
            raise ValueError("文件中没有自旋状态数据")
    return states
states = load_states("states.csv")
def calculate_energy(states):
    energies = []
    for state in states:
        n = len(state)
        energy = 0
        for i in range(n):
            for j in range(i + 1, n):
                energy += state[i] * state[j]
        energies.append(-energy)
    summary={
    "count": len(energies),
    "min": min(energies),
    "mean": sum(energies)/len(energies),
    }
    return  energies, summary
energies, summary = calculate_energy(states)
numpy_energies = []

for state in states:
    result = calculate_energy_numpy(state)
    numpy_energies.append(result)

print("循环结果：", energies)
print("矩阵结果：", numpy_energies)
print("是否一致：", np.allclose(energies, numpy_energies))
with open("summary.json", "w",encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("摘要已保存")
with open("summary.json", "r",encoding="utf-8") as f:
    loaded_summary = json.load(f)
print(loaded_summary)
print(loaded_summary == summary)
n = len(states[0])

headers = []
for i in range(n):
    headers.append(f"s{i}")
headers.append("energy")

with open("results.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)

    # 写入动态生成的列名
    writer.writerow(headers)

    for state, energy in zip(states, energies):
        # 把状态列表和一个能量值拼成一行
        row = state + [energy]
        writer.writerow(row)
