from .common import *
import ast
import tempfile


def official_training_function(clip):
    """Run the public optimizer/loop verbatim, skipping its diagnostic preloads/SVD."""
    tree = ast.parse((SOURCE / 'train.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_training')
    start = next(i for i, n in enumerate(fn.body) if isinstance(n, ast.Assign)
                 and any(isinstance(x, ast.Name) and x.id == 'optimizer' for x in n.targets))
    fn.body = ast.parse('VALIDATION = False\ntotal_iters = args.n_iters * args.shots').body + fn.body[start:]
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    scope = {'torch': torch, 'F': F, 'clip': clip, 'tqdm': lambda x: x,
             'cls_acc': lambda output, target: 100 * float((output.argmax(1) == target).float().mean()),
             'evaluate_model': lambda *a: 0., 'save_model': lambda *a: None}
    exec(compile(module, str(SOURCE / 'train.py'), 'exec'), scope)
    return scope['run_training']


def main():
    prepare_base(); model, clip = build_svd(1, 'caltech101'); reference = copy.deepcopy(model)
    manifest = native.load_manifest('caltech101', 1); cfg = native.make_config('caltech101', 1)
    loader = epoch_loader(train_dataset(manifest, cfg), cfg, 1, 0)
    it = iter(loader); batches = [next(it), next(it)]; del it, loader
    tokens = tokens_for(clip, manifest); optim, scheduler = optimizer_for(model, 'caltech101')
    rng = native.rng_state(); model.train(); torch.cuda.synchronize(); started = time.monotonic()
    for batch in batches: svd_step(model, optim, scheduler, batch, tokens, check_grad=True)
    torch.cuda.synchronize(); seconds = time.monotonic() - started
    class FinishedVerification(Exception): pass
    class TwoBatches:
        used = False
        def __iter__(self):
            if self.used: raise FinishedVerification()
            self.used = True
            return iter([(b['img'], b['label']) for b in batches])
    args = svd_args('caltech101'); args.model = 'CLIP'; args.save_path = None
    native.restore_rng(rng)
    with contextlib.redirect_stdout(io.StringIO()):
        try: official_training_function(clip)(args, reference, 100.,
                    SimpleNamespace(classnames=manifest['class_names'], template=svd_config('caltech101')['template']),
                    TwoBatches(), None, None)
        except FinishedVerification: pass
        else: raise AssertionError('public training loop must run exactly two verification updates')
    first = svd_weights(model); second = svd_weights(reference)
    error = max(float((first[k] - second[k]).abs().max()) for k in first)
    assert all(torch.equal(first[k], second[k]) for k in first), error
    assert any(not torch.equal(first[k], p.detach().cpu()) for k, p in build_svd(1, 'caltech101')[0].named_parameters() if k in first)
    # Check deterministic partial-epoch replay without consuming production data/RNG.
    loader1 = epoch_loader(train_dataset(manifest, cfg), cfg, 1, 0); it = iter(loader1)
    replay = next(it); assert torch.equal(replay['img'], batches[0]['img']) and torch.equal(replay['index'], batches[0]['index'])
    del it, loader1
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'resume.pt'
        save_svd(path, model, optim, scheduler, 2, 0, 2, {'verification': True}, {})
        opt2, sch2 = optimizer_for(reference, 'caltech101')
        assert restore_svd(path, reference, opt2, sch2, {'verification': True})[:3] == (2, 0, 2)
        rng = native.rng_state(); svd_step(model, optim, scheduler, batches[0], tokens)
        native.restore_rng(rng); svd_step(reference, opt2, sch2, batches[0], tokens)
        assert all(torch.equal(value, svd_weights(reference)[name]) for name, value in svd_weights(model).items())
    report = {'state': 'passed', 'official_public_training_loop_two_updates_bitwise': True,
              'maximum_singular_value_parameter_error': error, 'resume_next_update_bitwise': True,
              'partial_epoch_replay_image_and_order_bitwise': True, 'trainable_parameters': 92160,
              'two_update_seconds_caltech': seconds, 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
              'completed': time.time()}
    native.atomic_json(ROOT / 'manifests/verification_svd.json', report); print(json.dumps(report), flush=True)
    del reference, opt2, sch2
    for p in model.parameters(): p.requires_grad_(False); p.grad = None
    model.eval()
    cfg, manifest, loaders, heads, initial, frozen, _, _ = make_svd_lfa_group('caltech101', 1,
                            (model, clip, 'verification-only', {'verification': True}))
    image = batches[0]['img'].cuda()
    with torch.no_grad(), torch.amp.autocast(device_type='cuda', dtype=torch.float16):
        text = model.encode_text(tokens); text = text / text.norm(dim=-1, keepdim=True)
    with torch.no_grad():
        visual = model.encode_image(image); visual = visual / visual.norm(dim=-1, keepdim=True)
        expected = (100. * visual @ text.t()).float()
    # Execute the complete public evaluation function on the same held-out
    # verification batch, including its asymmetric autocast scopes.
    tree = ast.parse((SOURCE / 'train.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate_model')
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    captured = []
    def collect_scores(scores, target):
        captured.append(scores.detach().clone())
        return 100 * float((scores.argmax(1) == target).float().mean())
    scope = {'torch': torch, 'clip': clip, 'tqdm': lambda x: x, 'cls_acc': collect_scores}
    exec(compile(module, str(SOURCE / 'train.py'), 'exec'), scope)
    scope['evaluate_model'](args, model, 100., [(batches[0]['img'], batches[0]['label'])],
        SimpleNamespace(classnames=manifest['class_names'], template=svd_config('caltech101')['template']))
    assert torch.equal(captured[0], expected)
    heads['full'].model.image_encoder(image)
    actual = heads['full'].model.image_encoder.frozen_adapted.source_logits()
    print(json.dumps({'bypass_max_error': float((actual - expected).abs().max()),
                      'bypass_prediction_mismatches': int((actual.argmax(1) != expected.argmax(1)).sum()),
                      'expected_dtype': str(expected.dtype), 'actual_dtype': str(actual.dtype)}), flush=True)
    assert torch.equal(actual, expected)
    references = {key: clone_trainer(trainer) for key, trainer in heads.items()}
    rng = native.rng_state()
    for trainer in references.values():
        trainer.set_model_mode('train'); native.restore_rng(rng); trainer.num_batches = 2
        for index, batch in enumerate(batches): trainer.batch_idx = index; trainer.forward_backward(batch)
    native.restore_rng(rng)
    for trainer in heads.values(): trainer.set_model_mode('train')
    for index, batch in enumerate(batches): shared_step(heads, batch, index, 2)
    head_error = 0.
    for key, trainer in heads.items():
        a = native.head_state(trainer); b = native.head_state(references[key])
        for name in a:
            head_error = max(head_error, float((a[name] - b[name]).abs().max()))
            assert torch.equal(a[name], b[name]), (key, name, head_error)
        wrapper = trainer.model.image_encoder.frozen_adapted
        assert not wrapper.training and state_hash(wrapper.state_dict()) == frozen[key]
        assert all(not p.requires_grad and p.grad is None for p in wrapper.parameters())
    native.atomic_json(ROOT / 'manifests/verification_svd_lfa.json', {
        'state': 'passed', 'source_final_text_and_visual_layer_capture_exact': True,
        'official_complete_evaluation_function_logits_bitwise': True,
        'source_logits_bypass_bitwise': True, 'shared_vs_independent_head_updates_bitwise': True,
        'maximum_head_parameter_error': head_error, 'frozen_source_immutable': True,
        'full_text_layers': 12, 'control_text_layers': 1, 'both_visual_layers': 12,
        'lfa_trainable_parameters': 2490368, 'completed': time.time()})
    print('LFA verification passed', flush=True)


if __name__ == '__main__': main()
