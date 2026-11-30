from .common import *
import argparse
import fcntl


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--seed', type=int, choices=[1, 2, 3], required=True); args = parser.parse_args()
    protocol = read(ROOT / 'configs/protocol_svd.json'); digest = native.file_hash(ROOT / 'configs/protocol_svd.json')
    assert read(ROOT / 'manifests/verification_svd.json')['state'] == 'passed'
    verify_code(protocol)
    locks = ROOT / 'state/locks_svd'; locks.mkdir(exist_ok=True)
    lock = (locks / f'{args.dataset}_seed{args.seed}.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    folder = ROOT / f'results/svd/{args.dataset}/seed{args.seed}'; folder.mkdir(parents=True, exist_ok=True)
    status = {'state': 'running', 'dataset': args.dataset, 'seed': args.seed,
              'gpu': os.environ.get('CUDA_VISIBLE_DEVICES', 'default'), 'pid': os.getpid(), 'started': time.time()}
    def update(**fields):
        status.update(fields, updated=time.time()); native.atomic_json(folder / 'status.json', status)
        print(json.dumps(fields), flush=True)
    try:
        if (folder / 'group_result.json').exists(): update(state='complete'); return
        update(phase='building_model')
        manifest = native.load_manifest(args.dataset, args.seed); cfg = native.make_config(args.dataset, args.seed)
        dataset = train_dataset(manifest, cfg); model, clip = build_svd(args.seed, args.dataset)
        tokens = tokens_for(clip, manifest); optim, scheduler = optimizer_for(model, args.dataset)
        identity = {'dataset': args.dataset, 'seed': args.seed, 'support_hash': manifest['support_hash'],
                    'test_order_hash': manifest['test_order_hash'], 'protocol_sha256': digest,
                    'clip_sha256': native.CLIP_HASH, 'initialization_sha256': protocol['initialization_sha256'],
                    'source_commit': protocol['source_commit'], 'hyperparameters': svd_config(args.dataset)}
        checkpoint = ROOT / f'checkpoints/svd/{args.dataset}/seed{args.seed}.pt'
        step = 0; epoch = 0; batch_start = 0; last = {}
        if checkpoint.exists(): step, epoch, batch_start, last = restore_svd(checkpoint, model, optim, scheduler, identity)
        journal = folder / 'steps'; journal.mkdir(exist_ok=True)
        update(phase='training', completed_steps=step, total_steps=TOTAL_STEPS)
        model.train()
        while step < TOTAL_STEPS:
            loader = epoch_loader(dataset, cfg, args.seed, epoch); started = time.monotonic(); model.train()
            for index, batch in enumerate(loader):
                if index < batch_start: continue
                metrics = svd_step(model, optim, scheduler, batch, tokens, check_grad=(step % 100 == 0)); step += 1
                if step % 20 == 0 or step == TOTAL_STEPS:
                    update(completed_steps=step, total_steps=TOTAL_STEPS, epoch=epoch + 1, batch=index + 1,
                           batches_per_epoch=len(loader), loss=metrics['loss'],
                           elapsed_epoch_seconds=time.monotonic() - started)
                if step % 100 == 0 or step == TOTAL_STEPS:
                    next_epoch, next_batch = (epoch + 1, 0) if index + 1 == len(loader) else (epoch, index + 1)
                    last = {'step': step, 'epoch': epoch, 'batch': index + 1, **metrics,
                            'lr_next': scheduler.get_last_lr()[0], 'batch_order_sha256': tensor_hash(batch['index']),
                            'first_augmented_image_sha256': tensor_hash(batch['img'][0])}
                    save_svd(checkpoint, model, optim, scheduler, step, next_epoch, next_batch, identity, last)
                    native.atomic_json(journal / f'step_{step:05d}.json', last)
                if step == TOTAL_STEPS: break
            epoch += 1; batch_start = 0
        # Fixed final iteration; the test set cannot select parameters or a checkpoint.
        update(phase='evaluating'); model.eval(); logits = []; labels = []; indices = []
        with torch.no_grad():
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                text = model.encode_text(tokens); text = text / text.norm(dim=-1, keepdim=True)
            loader = test_loader(cfg, manifest)
            for index, batch in enumerate(loader):
                visual = model.encode_image(batch['img'].cuda()); visual = visual / visual.norm(dim=-1, keepdim=True)
                scores = 100. * visual @ text.t()
                logits.append(scores.float().cpu().numpy()); labels.append(batch['label'].numpy()); indices.append(batch['index'].numpy())
                update(batch=index + 1, batches=len(loader))
        scores = np.concatenate(logits); target = np.concatenate(labels); order = np.concatenate(indices); pred = scores.argmax(1)
        assert target.tolist() == [row[1] for row in manifest['test']] and np.array_equal(order, np.arange(len(target)))
        assert np.isfinite(scores).all()
        with (folder / 'predictions.npz.tmp').open('wb') as stream:
            np.savez_compressed(stream, logits=scores, predictions=pred, labels=target, indices=order)
        (folder / 'predictions.npz.tmp').replace(folder / 'predictions.npz')
        result = {'state': 'complete', 'dataset': args.dataset, 'seed': args.seed, 'identity': identity,
                  'accuracy': 100 * float((pred == target).mean()), 'correct': int((pred == target).sum()), 'total': len(target),
                  'steps': TOTAL_STEPS, 'trainable_parameters': 92160, 'validation_used': False,
                  'checkpoint_sha256': native.file_hash(checkpoint), 'predictions_sha256': native.file_hash(folder / 'predictions.npz'),
                  'selection': 'fixed official 3200 iterations; no validation or test selection',
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'completed': time.time()}
        native.atomic_json(folder / 'result.json', result)
        native.atomic_json(folder / 'group_result.json', {'state': 'complete', 'models': 1, 'protocol_sha256': digest,
                           'accuracy': result['accuracy'], 'completed': time.time()})
        update(state='complete', phase='complete', completed_models=1)
    except BaseException as exc:
        update(state='error', error=repr(exc)); raise


if __name__ == '__main__': main()
