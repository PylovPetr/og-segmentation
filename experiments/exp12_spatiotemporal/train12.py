"""Переобучение ансамбля из 5 U-Net og_exp11 (этап S1, те же пациенты ACDC 001-100 и параметры) в results11/models.
Нужно, если папка results11 og_exp11 с сетями не сохранилась. Профиль θ_д (s3_source.json) и разбиение
(setup.json) - из расчёта og_exp11."""
import json
import os
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import data11 as Dd
import run11

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    acdc = sys.argv[1] if len(sys.argv) > 1 else run11.DEF_ACDC
    out = os.path.join(HERE, "results11")
    run11.OUT = out
    setup = json.load(open(os.path.join(out, "setup.json"), encoding="utf-8"))
    tr = set(setup["train_patients"])
    cases = [c for c in Dd.acdc_cases(acdc) if c["patient"] in tr]
    cfg = dict(run11.FULL)
    cfg["net"] = dict(run11.NET, learn_lam=False)
    import torch
    import net11
    dev = net11.device_auto("auto")
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    run11.log(f"Переобучение сетей: {len(tr)} пациентов, {len(cases)} кадров, устройство {dev}")
    run11.stage_train(cfg, cases, dev)
    run11.log("Сети готовы: " + os.path.join(out, "models"))


if __name__ == "__main__":
    main()
