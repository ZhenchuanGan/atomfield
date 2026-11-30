"""Publish a live, atomic results table. Only completed full held-outs enter test columns."""
import csv
from datetime import datetime
import fcntl
import json

from .data import MODELS, OUT, TASKS


def state(folder):
    for filename, label in (("test.json","完成"),("failure.json","运行失败"),("progress.json","训练中"),("config.json","首轮")):
        path=folder/filename
        if path.is_file():
            result=json.loads(path.read_text())
            if filename=="progress.json":
                with (folder/"job.lock").open("a") as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        label="等待续训"
                    except BlockingIOError:
                        pass
            return label,result
    return "排队",{}


def publish():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"publish.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        records=[]
        for dataset,targets in TASKS.items():
            for target in targets:
                for model in MODELS:
                    label, info=state(OUT/dataset/target/model)
                    records.append(dict(dataset=dataset,target=target,model=model,status=label,
                        epoch=info.get("epoch",info.get("epochs","")), val_target_mae=info.get("val_mae",""),
                        val_force_mae=info.get("val_force_mae",""),test_target_mae=info.get("test_mae",""),
                        test_force_mae=info.get("test_force_mae",""),test_n=info.get("n_evaluated","")))
        temp=OUT/"status.tmp.csv"
        with temp.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
        temp.replace(OUT/"status.csv")
        completed=sum(r["status"]=="完成" for r in records)
        lines=["# FreeCG 协议本地重训进度","",f"更新时间 {datetime.now().astimezone().isoformat(timespec='seconds')}。正式测试已完成 {completed}/{len(records)}。","",
               "MD 两项 MAE 依次为总能量（kcal/mol）和全原子力分量（kcal/mol/Å）。QM9 使用 PyG 原单位，正文中的热化学和轨道能量以 eV 存储，和论文 meV 比较时乘 1,000。μ 为 D，α 为 a₀³，⟨r²⟩ 为 a₀²，Cᵥ 为 cal/(mol·K)。","",
               "训练中单元格显示已完成轮数。已完成单元格显示正式测试 MAE。各列按同一数据切分进行。","",
               "| 数据集 | 体系或标签 | AtomField | FreeCG | MACE | PaiNN |","|---|---|---:|---:|---:|---:|"]
        for i in range(0,len(records),4):
            group=records[i:i+4]
            cells=[]
            for r in group:
                if r["status"]=="完成":
                    value=f'{r["test_target_mae"]:.6g}'
                    if r["test_force_mae"] is not None:
                        value+=f' / {r["test_force_mae"]:.6g}'
                else:
                    value=r["status"]+(f'（{r["epoch"]}）' if r["epoch"]!="" else "")
                cells.append(value)
            lines.append("| "+" | ".join([group[0]["dataset"],group[0]["target"],*cells])+" |")
        lines+=["","[逐任务状态与验证误差](status.csv) · [研究协议](REPORT.md)"]
        temp=OUT/"STATUS.tmp.md"
        temp.write_text("\n".join(lines)+"\n")
        temp.replace(OUT/"STATUS.md")


if __name__=="__main__":
    publish()
