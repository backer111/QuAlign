"""Declare the paper's QRA trajectories and the matched native GraIL recipe."""

from pathlib import Path
import argparse, hashlib, json, os, time


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop", type=int, choices=(2,), default=2)
    parser.add_argument("--variant", choices=("full", "grail"), required=True)
    args = parser.parse_args()
    hop = args.hop
    os.chdir(os.environ["ARTA_ABLATION_ROOT"])
    target = Path("plan/training.json")
    target.parent.mkdir(exist_ok=True)
    assert not target.exists()
    root = Path(os.environ["ARTA_ABLATION_ROOT"])
    cases = []
    terminal = []
    raw = {}

    def add(
        ds,
        stage,
        epochs,
        lr,
        drop=0.0,
        edge=0.5,
        query=0.0,
        loss="margin1",
        parent=None,
        parent_epoch=None,
        scene=None,
        paired=False,
        view=1.0,
        **extra,
    ):
        name = ds + "-" + stage + "-s2026"
        checkpoint_epochs = extra.pop(
            "checkpoint_epochs",
            sorted(set([0, epochs] + (list(range(1, epochs + 1)) if stage.startswith("final") else []))),
        )
        entry = dict(
            id=name,
            dataset=ds,
            variant=args.variant,
            seed=2026,
            stage=stage,
            epochs=epochs,
            hyperparameters=dict(
                hop=hop,
                batch_size=16,
                lr=lr,
                dropout=drop,
                edge_dropout=edge,
                l2=0.0005,
                margin=10,
                clip=1000,
                early_stop=0,
                num_epochs=epochs,
            ),
            query_dropout=query,
            full_view_probability=view,
            loss=loss,
            paired_views=paired,
            parent=parent,
            parent_epoch=parent_epoch,
            scenario=scene,
            run="runs/" + name,
            checkpoint_epochs=checkpoint_epochs,
            TEST_used_for_selection=False,
            **extra,
        )
        if loss == "listwise3":
            entry["hyperparameters"]["l2"] = 0.0
        cases.append(entry)
        return name

    for version in [1, 2, 3, 4]:
        fb = "fb237_v" + str(version)
        nell = "nell_v" + str(version)
        wn = "WN18RR_v" + str(version)
        for ds in (wn, nell, fb):
            raw[ds] = {
                str(Path("data") / ds / (split + ".txt")): sha(root / "data" / ds / (split + ".txt"))
                for split in ("train", "valid")
            }
        if args.variant == "grail":
            for ds in (wn, nell, fb):
                job = add(ds, "native", 100, 0.01, checkpoint_epochs=list(range(3, 100, 3)) + [100])
                for scenario in ("inductive", "transductive"):
                    terminal.append(
                        dict(
                            dataset=ds,
                            scenario=scenario,
                            job=job,
                            head_bound=0.0,
                            VALID_selection="MRR_then_Hits10_then_earliest",
                        )
                    )
            continue
        base = add(fb, "cold", 21, 0.01)
        ind = add(
            fb, "paired-ind", 1, 0.001, parent=base, parent_epoch=21, scene="inductive", paired=True, view=0.5
        )
        ind = add(fb, "hard-ind", 1, 0.001, loss="hard3", parent=ind, parent_epoch=1, scene="inductive")
        end = add(fb, "final-ind", 6, 0.003, loss="hard3", parent=ind, parent_epoch=1, scene="inductive")
        terminal.append(
            dict(
                dataset=fb,
                scenario="inductive",
                job=end,
                head_bound=0.0,
                VALID_selection="MRR_then_Hits10_then_earliest",
            )
        )
        td = add(
            fb,
            "paired-trans",
            12,
            0.001,
            parent=base,
            parent_epoch=21,
            scene="transductive",
            paired=True,
            view=0.5,
        )
        end = add(fb, "final-trans", 9, 0.001, loss="hard3", parent=td, parent_epoch=12, scene="transductive")
        terminal.append(
            dict(
                dataset=fb,
                scenario="transductive",
                job=end,
                head_bound=0.0,
                VALID_selection="MRR_then_Hits10_then_earliest",
            )
        )
        if version == 1:
            ind = add(
                nell,
                "cold-ind",
                62,
                0.01,
                drop=0.1,
                query=0.5,
                scene="inductive",
                learning_rate_by_epoch={"51": 0.005},
            )
        else:
            ind = add(nell, "cold-ind", 62, 0.005, drop=0.1, query=0.5, scene="inductive")
        ind = add(
            nell,
            "paired-ind",
            1,
            0.001,
            drop=0.1,
            query=0.5,
            parent=ind,
            parent_epoch=62,
            scene="inductive",
            paired=True,
        )
        end = add(nell, "final-ind", 6, 0.003, loss="hard3", parent=ind, parent_epoch=1, scene="inductive")
        nell_target = dict(
            dataset=nell,
            scenario="inductive",
            job=end,
            head_bound=0.0,
            VALID_selection="MRR_then_Hits10_then_earliest",
        )
        if version == 1:
            nell_target["archived_VALID_floors"] = {"MRR": 0.5629637965060899, "Hits@10": 0.7524752475247525}
        terminal.append(nell_target)
        td = add(nell, "cold-trans", 48, 0.005, scene="transductive")
        td = add(
            nell, "cyclic-trans", 6, 0.001, loss="cyclic3", parent=td, parent_epoch=48, scene="transductive"
        )
        td = add(nell, "hard-trans", 6, 0.001, loss="hard3", parent=td, parent_epoch=6, scene="transductive")
        end = add(
            nell, "final-trans", 6, 0.0003, loss="hard3", parent=td, parent_epoch=6, scene="transductive"
        )
        terminal.append(
            dict(
                dataset=nell,
                scenario="transductive",
                job=end,
                head_bound=0.0,
                VALID_selection="MRR_then_Hits10_then_earliest",
            )
        )
        ind = add(wn, "cold-ind", 39, 0.0025, loss="cyclic3", scene="inductive")
        ind = add(wn, "hard-ind", 1, 0.001, loss="hard3", parent=ind, parent_epoch=39, scene="inductive")
        a = add(
            wn,
            "hybrid-a",
            3,
            0.0005,
            loss="hybrid3",
            parent=ind,
            parent_epoch=1,
            scene="inductive",
            hard_weight=1.0,
        )
        b = add(
            wn,
            "hybrid-b",
            1,
            0.002,
            loss="hybrid3",
            parent=ind,
            parent_epoch=1,
            scene="inductive",
            hard_weight=0.5,
        )
        mix = wn + "-mix-s2026"
        cases.append(
            dict(
                id=mix,
                dataset=wn,
                variant="full",
                seed=2026,
                stage="mix",
                kind="parameter_average",
                donors=[dict(job=a, epoch=3, coefficient=0.9), dict(job=b, epoch=1, coefficient=0.1)],
                run="runs/" + mix,
                TEST_used_for_selection=False,
            )
        )
        ind = add(
            wn,
            "anchor-ind",
            12,
            0.00003,
            loss="listwise3",
            parent=mix,
            parent_epoch=0,
            scene="inductive",
            temperature=5.0,
            anchor_strength=100.0,
        )
        end = add(
            wn,
            "final-ind",
            64,
            0.0001,
            edge=0.0,
            loss="listwise3",
            parent=ind,
            parent_epoch=12,
            scene="inductive",
            temperature=5.0,
            anchor_strength=0.0,
        )
        terminal.append(
            dict(
                dataset=wn,
                scenario="inductive",
                job=end,
                head_bound=5.0,
                VALID_selection="Hits10_then_MRR_then_earliest",
                head=dict(
                    hidden=32,
                    epochs=128,
                    lr=0.001,
                    temperature=0.5,
                    hard_weight=1.0,
                    weight_decay=0.001,
                    batch_size=512,
                    gradient_clip=10.0,
                    checkpoint_epochs=[0, 1, 2, 4, 8, 16, 32, 64, 128],
                ),
                head_selection="Hits10_then_MRR_then_earliest",
            )
        )
        if version == 1:
            terminal[-1]["archived_VALID_floors"] = {"MRR": 0.8056652639192962}
            terminal[-1]["archived_head_VALID_floors"] = {"MRR": 0.8063648083555937}
        td = add(wn, "cold-trans", 30, 0.005, drop=0.1, loss="cyclic3", scene="transductive")
        end = add(wn, "final-trans", 6, 0.003, loss="hard3", parent=td, parent_epoch=30, scene="transductive")
        terminal.append(
            dict(
                dataset=wn,
                scenario="transductive",
                job=end,
                head_bound=0.0,
                VALID_selection="MRR_then_Hits10_then_earliest",
            )
        )
    sources = {
        str(p): sha(p)
        for folder in ["controlled", "model/dgl", "utils", "subgraph_extraction"]
        for p in Path(folder).glob("*.py")
    }
    recipes = dict(
        created=time.time(),
        hop=hop,
        variant=args.variant,
        selection_uses_only_VALID=True,
        seeds=[2026],
        versions=[1, 2, 3, 4],
        scenarios=["inductive", "transductive"],
        cases=cases,
        terminal=terminal,
        TRAIN_VALID_sha256=raw,
        source_sha256=sources,
    )
    target.write_text(json.dumps(recipes, indent=2))
    print(
        json.dumps(
            dict(
                status="training_plan_frozen",
                cases=len(cases),
                scenario_count=len(terminal),
                recipe_sha256=sha(target),
            )
        )
    )
    tasks = []
    for ds in raw:
        for seed in [1101729, 2101729]:
            tasks.append(
                dict(
                    dataset=ds,
                    seed=seed,
                    raw_cache="data/" + ds + "/paperfinal_negative_raw_s" + str(seed) + "_v1",
                    aligned_cache="data/" + ds + "/paperfinal_negative_aligned_s" + str(seed) + "_v1",
                    report="audit/negative_pools/" + ds + "-s" + str(seed) + ".json",
                )
            )
    negatives = dict(
        hop=hop,
        source_sha256=sources,
        data_sha256={k: v for m in raw.values() for k, v in m.items()},
        original_cache_paths={ds: f"data/{ds}/paperfinal_shared_seed1729_hop{hop}_v1" for ds in raw},
        tasks=tasks,
        TEST_used=False,
        negative_seeds_are_data_corruption_pools_not_model_replication_seeds=True,
    )
    Path("plan/negative_pools.json").write_text(json.dumps(negatives, indent=2))
    Path("audit/negative_pools").mkdir(exist_ok=True)


if __name__ == "__main__":
    main()
