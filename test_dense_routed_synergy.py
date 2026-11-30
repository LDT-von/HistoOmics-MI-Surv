"""Gradient, frozen-state and view-order contracts for the routed synergy branch."""

import copy

import pytest
import torch
from torch.nn import functional as F

from cancer_parity import discrete_nll, discrete_survival
from dense_routed_synergy import RoutedSynergy, fit_routed_head, routed_head_objective
from dense_transformer import TokenTransformer


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def batch(n=7):
    g = torch.Generator().manual_seed(104)
    return {'baseline': torch.randn(n, 3, generator=g, requires_grad=True),
            'path': torch.randn(n, 3, 4, 8, generator=g, requires_grad=True),
            'rna': torch.randn(n, 3, 4, 8, generator=g, requires_grad=True),
            'label': torch.arange(n) % 3, 'censorship': torch.arange(n) % 2}


def nll(logits, rows):
    return discrete_nll(logits, rows['label'], rows['censorship'], alpha=0.)


def test_cross_view_terms_have_expected_gradients_and_do_not_train_teacher_or_offset():
    torch.manual_seed(29)
    data = batch()
    student = RoutedSynergy(8, 3)
    teacher = RoutedSynergy(8, 3).eval().requires_grad_(False)
    loss, terms = routed_head_objective(student, data, stage='student', teacher=teacher, survival_loss=nll)
    with torch.no_grad():
        a, b = [student(data['path'][:, v], data['rna'][:, v]) for v in (1, 2)]
        fa, fb = [teacher(data['path'][:, v], data['rna'][:, v]) for v in (1, 2)]
        expected = 1 - (F.cosine_similarity(a, fb).mean() + F.cosine_similarity(b, fa).mean()) / 2
        torch.testing.assert_close(terms['alignment'], expected)
    assert set(terms) == {'nll', 'alignment', 'entropy', 'hsic'}
    for name, term in terms.items():
        attention, readout = torch.autograd.grad(term, (student.attention.self_attn.in_proj_weight,
                                                        student.readout.weight), allow_unused=True,
                                                 retain_graph=True)
        assert torch.isfinite(attention).all() and attention.abs().sum() > 0
        if name == 'nll':
            assert torch.isfinite(readout).all() and readout.abs().sum() > 0
        else:
            assert readout is None
    loss.backward()
    assert all(data[k].grad is None for k in ('baseline', 'path', 'rna'))
    assert all(p.grad is None for p in teacher.parameters())


def test_three_view_teacher_training_isolated_and_student_replays():
    torch.manual_seed(11)
    data = batch()
    fusion = TokenTransformer(8, contextual=True)
    teacher = RoutedSynergy(8, 3)
    teacher.initialize_from_fusion(fusion)
    fusion_before = copy.deepcopy(fusion.state_dict())
    torch.testing.assert_close(fusion.state_dict(), teacher.attention.state_dict(), rtol=0, atol=0)
    expected = torch.stack([nll(teacher.logits(data['baseline'], data['path'][:, v], data['rna'][:, v]), data)
                            for v in range(3)]).mean()
    got, terms = routed_head_objective(teacher, data, stage='teacher', survival_loss=nll)
    torch.testing.assert_close(got, expected)
    assert set(terms) == {'nll'}
    fit_args = dict(epochs=2, lr=.003, survival_loss=nll)
    teach_history = fit_routed_head(teacher, lambda _: [data], stage='teacher', **fit_args)
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    assert all(row['patients'] == len(data['path']) for row in teach_history)
    assert not torch.equal(fusion.state_dict()['linear1.weight'], teacher.attention.linear1.weight)
    torch.testing.assert_close(fusion.state_dict(), fusion_before, rtol=0, atol=0)
    frozen = copy.deepcopy(teacher.state_dict())
    student = RoutedSynergy(8, 3)
    initial = copy.deepcopy(student)
    ref = data['baseline'], data['path'][:, 0], data['rna'][:, 0]
    history = fit_routed_head(student, lambda _: [data], stage='student', teacher=teacher, **fit_args)
    assert all(row['hsic_valid_patients'] == len(data['path']) for row in history)
    assert not torch.equal(student.attention.linear1.weight, initial.attention.linear1.weight)
    torch.testing.assert_close(teacher.state_dict(), frozen, rtol=0, atol=0)
    replay = RoutedSynergy(8, 3)
    replay.load_state_dict(student.state_dict())
    replay.eval()
    with torch.no_grad():
        torch.testing.assert_close(replay.logits(*ref), student.logits(*ref), rtol=0, atol=0)
        torch.testing.assert_close(discrete_survival(replay.logits(*ref)),
                                   discrete_survival(student.logits(*ref)), rtol=0, atol=0)


def test_matching_student_budget_and_small_batch_support():
    data = batch(1)
    student = RoutedSynergy(8, 3)
    history = fit_routed_head(student, lambda _: [data], stage='student', weights=(0., .1, .1),
                              epochs=1, lr=.003, survival_loss=nll)
    assert history[0]['hsic_valid_patients'] == history[0]['entropy_valid_patients'] == 0
    assert history[0]['hsic'] == history[0]['entropy'] == 0
    ref_only = {**data, 'path': data['path'][:, :1], 'rna': data['rna'][:, :1]}
    _, terms = routed_head_objective(student, ref_only, stage='student', weights=(0, 0, 0),
                                     survival_loss=nll)
    assert set(terms) == {'nll'}
    with pytest.raises(ValueError, match='both augmentation views'):
        routed_head_objective(student, ref_only, stage='student', survival_loss=nll)
    with pytest.raises(ValueError, match='frozen teacher'):
        routed_head_objective(student, data, stage='student', teacher=RoutedSynergy(8, 3),
                              survival_loss=nll)
