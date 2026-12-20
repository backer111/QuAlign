from settings import WORK, RESULT, PHASE, SCENES_TEST, schedule, selected
"""Train a baseline, select on VALID, then score the unchanged QRT TEST candidates."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import time

import numpy as np
import torch

from common_protocol import (
    BASE, OUTPUT, ROOT, candidate_input, freeze_json, json_atomic, load_training,
    restore_rng, rng_state, score_archive, seed_all, sha, torch_atomic, training_negatives,
)

SCENES = ('inductive', 'transductive')


class Evaluation:
    def __init__(self, recipe, dataset, scene, split):
        self.arrays, triples, self.certificate = candidate_input(dataset, scene, split, recipe.relations)
        metadata = self.certificate['source_metadata']
        self.context = recipe.context(metadata['dataset'], metadata['entities'], 'evaluation')
        self.source_indices = np.asarray(metadata['source_indices'], dtype=np.int64)
        self.rows = triples
        self.unique_rows = None
        self.inverse = None

    def prepare(self, progress):
        if self.unique_rows is not None:
            return
        # Featurize first occurrences only. All input signatures are label-independent.
        unique_triples, first, inverse = np.unique(self.rows, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first)
        remap = np.empty(len(unique_triples), dtype=np.int64)
        representatives = {}
        self.unique_rows = []
        for number, index in enumerate(order):
            row = unique_triples[index]
            _, signature = self.context.get(row)
            if signature not in representatives:
                representatives[signature] = len(self.unique_rows)
                self.unique_rows.append(row)
            remap[index] = representatives[signature]
            if (number + 1) % 5000 == 0:
                progress(number + 1, len(unique_triples), 'features')
        self.inverse = remap[inverse]

    @torch.no_grad()
    def scores(self, recipe, batch_size, progress):
        self.prepare(progress)
        recipe.model.eval()
        values = []
        for start in range(0, len(self.unique_rows), batch_size):
            block = self.unique_rows[start:start + batch_size]
            features = [self.context.get(row)[0] for row in block]
            values.extend(recipe.predict(features, training=False).reshape(-1).cpu().tolist())
            if start and start % (batch_size * 100) == 0:
                progress(start, len(self.unique_rows), 'scoring')
        values = np.asarray(values, dtype=np.float64)
        if len(values) != len(self.unique_rows) or not np.isfinite(values).all():
            raise RuntimeError('The model did not score every unique evaluation input.')
        pos = self.arrays['binary_positive_indices']
        neg = self.arrays['binary_negative_indices']
        return dict(raw_scores=values[self.inverse], input_indices=self.inverse,
                    source_indices=self.source_indices, offsets=self.arrays['offsets'],
                    binary_positive_indices=pos, binary_negative_indices=neg,
                    binary_labels=np.r_[np.ones(len(pos)), np.zeros(len(neg))])

    def close(self):
        self.context.close()


def describe_parameters(model):
    parameters = {name: {'shape': list(value.shape), 'count': value.numel(),
                         'trainable': value.requires_grad, 'dtype': str(value.dtype)}
                  for name, value in model.named_parameters()}
    return {'total_parameters': sum(item['count'] for item in parameters.values()),
            'trainable_parameters': sum(item['count'] for item in parameters.values() if item['trainable']),
            'parameter_bytes': sum(value.numel() * value.element_size() for value in model.parameters()),
            'parameters': parameters,
            'buffers': {name: {'shape': list(value.shape), 'count': value.numel()}
                        for name, value in model.named_buffers()}}


def training_indices(recipe, context, positive, progress):
    if not getattr(recipe, 'filter_empty_train_paths', False):
        return np.arange(len(positive), dtype=np.int64)
    kept = []
    for index, row in enumerate(positive):
        feature, _ = context.get(row)
        if recipe.usable_training_positive(feature):
            kept.append(index)
        if (index + 1) % 5000 == 0:
            progress(stage='TRAIN_features', processed=index + 1, total=len(positive), kept=len(kept))
    if not kept:
        raise RuntimeError('Upstream training path filter leaves no positive examples.')
    return np.asarray(kept, dtype=np.int64)


def run(recipe_type, adapter_file, dataset, smoke=False, recipe_arguments=None):
    seed_all()
    entities, relations, positive = load_training(dataset)
    if getattr(recipe_type, 'sort_training', False):
        positive = positive[np.argsort(positive[:, 2], kind='stable')]
    negative = training_negatives(positive, len(entities))
    recipe = recipe_type(relations, **({'dataset':dataset} if recipe_type.method in ('REST','S2DN') else {}))
    if (recipe.method, dataset) in {("S2DN","fb237_v4"), ("LogCo-Lmax2-hop3","fb237_v4"), ("SNRI-hop3","fb237_v3")}:
        from compact import install
        install(recipe)
    recipe.epochs, recipe.validation_every = schedule(recipe.method,dataset)
    recipe.config['epochs'] = recipe.epochs
    directory = WORK / recipe.method / dataset
    evaluation_output = RESULT / recipe.method / dataset
    if not smoke:
        directory.mkdir(parents=True, exist_ok=True)
    validation_every = getattr(recipe, 'validation_every', 1)
    config = dict(method=recipe.method, dataset=dataset, seed=2026, hop=getattr(recipe,'hop',2),
                  validation_every=validation_every,
                  protocol_sha256=sha(BASE / 'inputs/protocol_manifest.json'),
                  train_support_sha256=sha(ROOT / 'data' / dataset / 'train.txt'),
                  adapter_sha256=sha(adapter_file), runner_sha256=sha(Path(__file__)),
                  common_protocol_sha256=sha(Path(__file__).with_name('common_protocol.py')),
                  negative_sampling='one matched random TRAIN-only corruption per positive, fixed before training',
                  training_negative_sha256=hashlib.sha256(negative.tobytes()).hexdigest(),
                  selection_metric='VALID MRR', selection_tie_break='earlier epoch', **recipe.config)

    def event(**fields):
        item = dict(method=recipe.method, dataset=dataset, pid=os.getpid(), updated=time.time(), **fields)
        if not smoke:
            json_atomic(directory / 'progress.json', item)
        print(json.dumps(item), flush=True)

    if not smoke:
        freeze_json(directory / 'configuration.json', config)
        freeze_json(evaluation_output / 'parameters.json', {
            'method': recipe.method, 'dataset': dataset, **describe_parameters(recipe.model),
            'configuration': config,
        })
    if PHASE == "test":
        for scene in SCENES_TEST:
            destination = evaluation_output / scene
            from settings import selected as frozen_model
            frozen = frozen_model(destination)
            if (destination / 'metrics.json').is_file():
                existing = json.loads((destination / 'metrics.json').read_text())
                assert existing['model_sha256'] == frozen['model_sha256']
                continue
            started = time.monotonic()
            recipe.model.load_state_dict(torch.load(ROOT / frozen['model_file'], map_location='cpu')['model'])
            evaluation = Evaluation(recipe, dataset, scene, 'test')
            try:
                scores = evaluation.scores(recipe, recipe.eval_batch_size, lambda done, total, step: event(
                    stage='test', scenario=scene, operation=step, completed=done, total=total))
                result = score_archive(destination / 'raw_scores.npz', scores)
                result.update(method=recipe.method, dataset=dataset, scenario=scene, split='test',
                              model_sha256=frozen['model_sha256'], selected_epoch=frozen['selected_epoch'],
                              candidate_sha256=evaluation.certificate['candidate_sha256'], configuration=config,
                              candidate_certificate=str((BASE / 'inputs' / dataset / scene / 'test/certificate.json').relative_to(ROOT)),
                              frozen_selection_sha256=sha(destination / 'frozen_selection.json'),
                              TEST_used_for_selection=False, selection='VALID MRR only')
                json_atomic(destination / 'metrics.json', result)
                event(stage='TEST_complete', scenario=scene, metrics=result['metrics'],
                      elapsed_seconds=time.monotonic() - started)
            finally:
                evaluation.close()
        event(stage='complete')
    
    
        return
    train = recipe.context(dataset, entities, 'train' if not smoke else 'smoke')
    optimizer = recipe.optimizer()
    scheduler = recipe.lr_scheduler(optimizer) if hasattr(recipe, 'lr_scheduler') else None
    start_epoch = 1
    needs_valid = False
    best = {scene: dict(mrr=-1.0, epoch=0) for scene in SCENES}

    if smoke:
        try:
            rows = [train.get(row)[0] for row in positive[:8]]
            corrupted = [train.get(row)[0] for row in negative[:8]]
            optimizer.zero_grad(set_to_none=True)
            if hasattr(recipe,'microbatch_backward'):
                loss = recipe.microbatch_backward(rows, corrupted)
                assert np.isfinite(loss)
            else:
                loss = recipe.loss(rows, corrupted)
                assert torch.isfinite(loss)
                loss.backward()
            assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                       for p in recipe.model.parameters())
            optimizer.step()
            if hasattr(recipe, 'check_equivalence'):
                recipe.check_equivalence(rows)
            # Exercise full scoring code on independently derived supports in both scenarios.
            models = {}
            for scene in SCENES:
                arrays, triples, certificate = candidate_input(dataset, scene, 'valid', relations)
                metadata = certificate['source_metadata']
                valid = recipe.context(metadata['dataset'], metadata['entities'], 'smoke-valid')
                try:
                    with torch.no_grad():
                        recipe.model.eval()
                        features = [valid.get(row)[0] for row in triples[:16]]
                        outputs = recipe.predict(features, training=False)
                        second = recipe.predict(features, training=False)
                        assert outputs.numel() == 16 and torch.isfinite(outputs).all()
                        torch.testing.assert_close(outputs, second, atol=2e-7, rtol=1e-6)
                        models[scene] = dict(candidate_sha256=certificate['candidate_sha256'],
                                             candidates=int(len(triples)), checked=int(outputs.numel()))
                finally:
                    valid.close()
            event(stage='actual_TRAIN_GPU_and_VALID_smoke_passed', loss=float(loss),
                  trainable_parameters=describe_parameters(recipe.model)['trainable_parameters'],
                  cuda_peak_mib=torch.cuda.max_memory_allocated() / 1024 ** 2, validation=models)
        finally:
            train.close()
        return

    latest = directory / 'latest_state.pt'
    if latest.is_file():
        state = torch.load(latest, map_location='cpu')
        if state['configuration'] != config:
            raise RuntimeError('A completed training checkpoint belongs to a different configuration.')
        recipe.model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if scheduler is not None:
            scheduler.load_state_dict(state['lr_scheduler'])
        restore_rng(state['rng'])
        needs_valid = state['needs_VALID']
        start_epoch = state['epoch'] if needs_valid else state['epoch'] + 1
        best = state['best']
        event(stage='resumed', epoch=start_epoch, pending_VALID=needs_valid)

    def save(epoch, pending_valid):
        torch_atomic(latest, dict(model=recipe.model.state_dict(), optimizer=optimizer.state_dict(),
                                  lr_scheduler=scheduler.state_dict() if scheduler is not None else None,
                                  rng=rng_state(), epoch=epoch, best=best, needs_VALID=pending_valid,
                                  configuration=config))

    evaluations = {}
    try:
        active = training_indices(recipe, train, positive, event)
        event(stage='TRAIN_ready', training_positives=len(active), total_training_triples=len(positive))
        for epoch in range(start_epoch, recipe.epochs + 1):
            patience = getattr(recipe, 'patience', None)
            if not needs_valid and patience is not None and all(epoch - 1 - best[scene]['epoch'] >= patience for scene in SCENES):
                event(stage='validation_early_stop', epoch=epoch - 1, patience=patience)
                break
            if not needs_valid:
                started = time.monotonic()
                recipe.model.train()
                order = np.random.permutation(active) if recipe.shuffle_training else active
                total_loss = 0.0
                for step, start in enumerate(range(0, len(order), recipe.batch_size), 1):
                    indices = order[start:start + recipe.batch_size]
                    positives = [train.get(positive[index])[0] for index in indices]
                    negatives = [train.get(negative[index])[0] for index in indices]
                    optimizer.zero_grad(set_to_none=True)
                    if hasattr(recipe,'microbatch_backward'):
                        loss = recipe.microbatch_backward(positives, negatives)
                        assert np.isfinite(loss)
                    else:
                        loss = recipe.loss(positives, negatives)
                        assert torch.isfinite(loss)
                        loss.backward()
                    optimizer.step()
                    total_loss += float(loss)
                    if step % 50 == 0:
                        event(stage='training', epoch=epoch, epochs=recipe.epochs, batch=step,
                              batches=(len(order) + recipe.batch_size - 1) // recipe.batch_size,
                              loss_so_far=total_loss / (start + len(indices)))
                if scheduler is not None:
                    scheduler.step()
                torch.cuda.synchronize()
                event(stage='training_epoch_complete', epoch=epoch, loss=total_loss / len(order),
                      seconds=time.monotonic() - started)
                validate_now = epoch % validation_every == 0 or epoch == recipe.epochs
                save(epoch, validate_now)
                if not validate_now:
                    continue
            for scene in SCENES:
                started = time.monotonic()
                if scene not in evaluations:
                    evaluations[scene] = Evaluation(recipe, dataset, scene, 'valid')
                evaluation = evaluations[scene]
                scores = evaluation.scores(recipe, recipe.eval_batch_size, lambda done, total, step: event(
                    stage='validation', epoch=epoch, scenario=scene, operation=step, completed=done, total=total))
                archive = score_archive(directory / f'latest_valid_{scene}.npz', scores)
                value = archive['metrics']['MRR']
                if value > best[scene]['mrr']:
                    best[scene] = dict(mrr=value, epoch=epoch)
                    torch_atomic(directory / f'selected_{scene}.pt', dict(
                        model=recipe.model.state_dict(), configuration=config, epoch=epoch,
                        validation_metrics=archive, validation_candidate_sha256=evaluation.certificate['candidate_sha256']))
                event(stage='VALID', epoch=epoch, scenario=scene, metrics=archive['metrics'], best=best[scene],
                      elapsed_seconds=time.monotonic() - started)
            save(epoch, False)
            needs_valid = False
    finally:
        train.close()
        for evaluation in evaluations.values():
            evaluation.close()

    for scene in SCENES:
        destination = evaluation_output / scene
        chosen = directory / f'selected_{scene}.pt'
        selected = torch.load(chosen, map_location='cpu')
        frozen = dict(method=recipe.method, dataset=dataset, scenario=scene, selected_epoch=selected['epoch'],
                      validation_metrics=selected['validation_metrics'],
                      validation_candidate_sha256=selected['validation_candidate_sha256'],
                      model_file=str(chosen.relative_to(ROOT)), model_sha256=sha(chosen),
                      configuration=config, TEST_used_for_selection=False)
        freeze_json(destination / 'frozen_selection.json', frozen)
