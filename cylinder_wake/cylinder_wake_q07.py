#!/usr/bin/env python3
"""
Cylinder-wake benchmark used in Section 4.14.

The script runs the standard PINN, R3-PINN, and proposed shared-bias method
for the clean, limited-observation, and 1% noise cases.  All reported rows are
computed from the current run; held-out velocity labels are used only for the
final evaluation.

The baseline and proposed implementations were kept together in this file so
that the three methods can be run under one observation and evaluation
protocol.  Helper names beginning with ``b_`` and ``p_`` simply keep those two
parts of the script separate.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

# Use double precision on CPU, as in the manuscript runs.
torch.set_default_dtype(torch.float64)


# Standard PINN and R3-PINN
b_DTYPE = torch.float64
b_DEVICE = torch.device('cpu')
b_SEED = 1234
b_NU = 0.01
b_Q_PHYS = 0.7
b_N_OBS = 5000
b_N_F = 384
b_N_FIXED_F = 1024
b_N_TEST_EVAL = 50000
b_N_RES_EVAL = 4096
b_OBS_BATCH = 1024
b_SOURCE_TAU_WINDOW_END = 6.3
b_PDE_TIME_EPS = 0.0001
b_ITERS = 15000
b_PREFIT_END = 1500
b_RAMP_END = 3000
b_ADAM_LR = 0.001
b_CLIP_VALUE = 10.0
b_DATA_WEIGHT = 10.0
b_MOM_WEIGHT = 1.0
b_CONT_WEIGHT = 1.0
b_CHECK_EVERY = 250
b_PRINT_EVERY = 500
b_TOL = 0.001
b_H_RAW = 363
b_EXPECTED_PARAMS = 2544
b_DATA_URL = 'https://github.com/maziarraissi/PINNs/raw/refs/heads/master/main/Data/cylinder_nektar_wake.mat'
b_METHOD_STANDARD = 'Standard PINN + Adam'
b_METHOD_R3 = 'R3-PINN + Adam'

def b_set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)

def b_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=b_DTYPE, device=b_DEVICE)

def b_count_params(model: nn.Module) -> int:
    return sum((p.numel() for p in model.parameters() if p.requires_grad))

def b_safe_rel_l2(err_num: float, ref_norm: float) -> float:
    return float(err_num / max(ref_norm, 1e-30))

def b_state_dict_equal(a: nn.Module, b: nn.Module) -> bool:
    sa, sb = (a.state_dict(), b.state_dict())
    if sa.keys() != sb.keys():
        return False
    return all((torch.equal(sa[k], sb[k]) for k in sa))

def b_maybe_download(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print('Dataset not found beside script; downloading original public file...')
    urllib.request.urlretrieve(b_DATA_URL, path)
    return path

@dataclass
class b_WakeData:
    X_star: np.ndarray
    source_tau_star: np.ndarray
    t_star: np.ndarray
    U_star: np.ndarray
    P_star: np.ndarray
    n_space: int
    n_time: int
    n_total: int
    xyz_lb: np.ndarray
    xyz_ub: np.ndarray
    obs_idx: np.ndarray
    X_obs: np.ndarray
    u_obs_train: np.ndarray
    v_obs_train: np.ndarray
    u_mean: float
    v_mean: float
    u_scale: float
    v_scale: float
    p_scale: float
    test_idx_eval: np.ndarray
    pde_valid_idx: np.ndarray

def b__normalize_loaded_shapes(X_star: np.ndarray, t_star: np.ndarray, U_star: np.ndarray, P_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_star = np.asarray(X_star, dtype=np.float64)
    t_star = np.asarray(t_star, dtype=np.float64).reshape(-1)
    U_star = np.asarray(U_star, dtype=np.float64)
    P_star = np.asarray(P_star, dtype=np.float64)
    if X_star.ndim != 2 or X_star.shape[1] != 2:
        raise ValueError(f'Expected X_star shape (N,2); got {X_star.shape}')
    N = X_star.shape[0]
    T = t_star.size
    if U_star.shape == (N, 2, T):
        pass
    elif U_star.shape == (N, T, 2):
        U_star = np.transpose(U_star, (0, 2, 1))
    elif U_star.shape == (T, N, 2):
        U_star = np.transpose(U_star, (1, 2, 0))
    else:
        raise ValueError(f'Unexpected U_star shape: {U_star.shape}')
    if P_star.shape == (N, T):
        pass
    elif P_star.shape == (T, N):
        P_star = P_star.T
    else:
        P_star = np.squeeze(P_star)
        if P_star.shape == (T, N):
            P_star = P_star.T
        if P_star.shape != (N, T):
            raise ValueError(f'Unexpected p_star shape: {P_star.shape}')
    return (X_star, t_star, U_star, P_star)

def b_flat_indices_to_coords(idx: np.ndarray, X_star: np.ndarray, t_star: np.ndarray) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    T = t_star.size
    i_space = idx // T
    i_time = idx % T
    return np.column_stack([X_star[i_space, 0], X_star[i_space, 1], t_star[i_time]]).astype(np.float64)

def b_flat_indices_to_uvp(idx: np.ndarray, U_star: np.ndarray, P_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    T = U_star.shape[2]
    i_space = idx // T
    i_time = idx % T
    u = U_star[i_space, 0, i_time]
    v = U_star[i_space, 1, i_time]
    p = P_star[i_space, i_time]
    return (u[:, None], v[:, None], p[:, None])

def b_load_wake(path: Path) -> b_WakeData:
    mat = scipy.io.loadmat(path)
    needed = ('X_star', 't', 'U_star', 'p_star')
    missing = [k for k in needed if k not in mat]
    if missing:
        raise KeyError(f'Dataset is missing keys: {missing}')
    X_star, source_tau_star, U_star, P_star = b__normalize_loaded_shapes(mat['X_star'], mat['t'], mat['U_star'], mat['p_star'])
    keep_t = source_tau_star <= b_SOURCE_TAU_WINDOW_END + 1e-12
    source_tau_star = source_tau_star[keep_t]
    U_star = U_star[:, :, keep_t]
    P_star = P_star[:, keep_t]
    t_star = np.power(b_Q_PHYS * source_tau_star, 1.0 / b_Q_PHYS)
    N = X_star.shape[0]
    T = t_star.size
    total = N * T
    positive_time_mask = t_star >= b_PDE_TIME_EPS
    pde_valid_idx = np.flatnonzero(np.tile(positive_time_mask, N)).astype(np.int64)
    xyz_lb = np.array([X_star[:, 0].min(), X_star[:, 1].min(), t_star.min()], dtype=np.float64)
    xyz_ub = np.array([X_star[:, 0].max(), X_star[:, 1].max(), t_star.max()], dtype=np.float64)
    rng_obs = np.random.RandomState(b_SEED)
    clean_obs_idx = rng_obs.choice(total, b_N_OBS, replace=False).astype(np.int64)
    obs_idx = clean_obs_idx.copy()
    X_obs = b_flat_indices_to_coords(obs_idx, X_star, t_star)
    u_obs, v_obs, _ = b_flat_indices_to_uvp(obs_idx, U_star, P_star)
    u_mean = float(np.mean(u_obs))
    v_mean = float(np.mean(v_obs))
    u_scale = max(float(np.std(u_obs)), 1e-12)
    v_scale = max(float(np.std(v_obs)), 1e-12)
    p_scale = max(float(np.mean(u_obs ** 2 + v_obs ** 2)), 1e-12)
    all_idx = np.arange(total, dtype=np.int64)
    mask = np.ones(total, dtype=bool)
    mask[clean_obs_idx] = False
    held = all_idx[mask]
    rng_test = np.random.RandomState(b_SEED + 888)
    test_idx_eval = rng_test.choice(held, b_N_TEST_EVAL, replace=False).astype(np.int64)
    return b_WakeData(X_star=X_star, source_tau_star=source_tau_star, t_star=t_star, U_star=U_star, P_star=P_star, n_space=N, n_time=T, n_total=total, xyz_lb=xyz_lb, xyz_ub=xyz_ub, obs_idx=obs_idx, X_obs=X_obs, u_obs_train=u_obs, v_obs_train=v_obs, u_mean=u_mean, v_mean=v_mean, u_scale=u_scale, v_scale=v_scale, p_scale=p_scale, test_idx_eval=test_idx_eval, pde_valid_idx=pde_valid_idx)

def b_sample_pde_flat_indices(n: int, data: b_WakeData, rng: np.random.RandomState) -> np.ndarray:
    candidates = data.pde_valid_idx
    replace = n > candidates.size
    return rng.choice(candidates, n, replace=replace).astype(np.int64)

def b_make_common_training_sets(data: b_WakeData, n_f: int, n_fixed_f: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed + 100)
    idx_f = b_sample_pde_flat_indices(n_f, data, rng)
    idx_fixed = b_sample_pde_flat_indices(n_fixed_f, data, rng)
    return (idx_f, idx_fixed)

class b_RawFeatureMap(nn.Module):

    def __init__(self, lb: np.ndarray, ub: np.ndarray):
        super().__init__()
        lb_t = b_tensor(lb.reshape(1, 3))
        ub_t = b_tensor(ub.reshape(1, 3))
        z_scale = 2.0 / (ub_t - lb_t)
        z_shift = -1.0 - lb_t * z_scale
        self.register_buffer('z_scale', z_scale)
        self.register_buffer('z_shift', z_shift)

    @property
    def out_dim(self) -> int:
        return 3

    def eval_with_derivs(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = X * self.z_scale + self.z_shift
        n = X.shape[0]
        dphi = torch.zeros((n, 3, 3), dtype=b_DTYPE, device=b_DEVICE)
        for c in range(3):
            dphi[:, c, c] = self.z_scale[0, c]
        d2phi = torch.zeros_like(dphi)
        return (z, dphi, d2phi)

class b_OneHiddenWakeNet(nn.Module):

    def __init__(self, feature_map: b_RawFeatureMap, width: int, seed: int, output_shift: np.ndarray, output_scale: np.ndarray):
        super().__init__()
        self.feature_map = feature_map
        self.width = int(width)
        self.register_buffer('output_shift', b_tensor(np.asarray(output_shift, dtype=np.float64).reshape(1, 3)))
        self.register_buffer('output_scale', b_tensor(np.asarray(output_scale, dtype=np.float64).reshape(1, 3)))
        g = torch.Generator(device='cpu')
        g.manual_seed(seed)
        d = feature_map.out_dim
        self.W1 = nn.Parameter(torch.randn(d, width, generator=g, dtype=b_DTYPE) * math.sqrt(2.0 / (d + width)))
        self.b1 = nn.Parameter(torch.zeros(width, dtype=b_DTYPE))
        self.W2 = nn.Parameter(torch.randn(width, 3, generator=g, dtype=b_DTYPE) * math.sqrt(2.0 / (width + 3)))
        self.b2 = nn.Parameter(torch.zeros(3, dtype=b_DTYPE))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        phi, _, _ = self.feature_map.eval_with_derivs(X)
        h = torch.tanh(phi @ self.W1 + self.b1)
        z = h @ self.W2 + self.b2
        return self.output_shift + self.output_scale * z

    def fields_and_derivs(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        phi, dphi, d2phi = self.feature_map.eval_with_derivs(X)
        a = phi @ self.W1 + self.b1
        h = torch.tanh(a)
        hp = 1.0 - h * h
        hpp = -2.0 * h * hp
        z = h @ self.W2 + self.b2
        Y = self.output_shift + self.output_scale * z
        n = X.shape[0]
        dY = torch.empty((n, 3, 3), dtype=b_DTYPE, device=b_DEVICE)
        d2Y = torch.empty_like(dY)
        for c in range(3):
            a_c = dphi[:, :, c] @ self.W1
            a_cc = d2phi[:, :, c] @ self.W1
            h_c = hp * a_c
            h_cc = hpp * a_c ** 2 + hp * a_cc
            dz_c = h_c @ self.W2
            dz_cc = h_cc @ self.W2
            dY[:, :, c] = dz_c * self.output_scale
            d2Y[:, :, c] = dz_cc * self.output_scale
        return (Y, dY, d2Y)

def b_build_standard_r3_models(data: b_WakeData) -> Dict[str, b_OneHiddenWakeNet]:
    output_shift = np.array([data.u_mean, data.v_mean, 0.0], dtype=np.float64)
    output_scale = np.array([data.u_scale, data.v_scale, data.p_scale], dtype=np.float64)
    standard = b_OneHiddenWakeNet(b_RawFeatureMap(data.xyz_lb, data.xyz_ub), b_H_RAW, b_SEED, output_shift, output_scale)
    r3 = b_OneHiddenWakeNet(b_RawFeatureMap(data.xyz_lb, data.xyz_ub), b_H_RAW, b_SEED, output_shift, output_scale)
    if b_count_params(standard) != b_EXPECTED_PARAMS or b_count_params(r3) != b_EXPECTED_PARAMS:
        raise RuntimeError(f'Parameter matching failed: Standard={b_count_params(standard)}, R3={b_count_params(r3)}')
    if not b_state_dict_equal(standard, r3):
        raise RuntimeError('Standard and R3 do not share identical initialization.')
    return {b_METHOD_STANDARD: standard, b_METHOD_R3: r3}

def b_pde_residual(model: b_OneHiddenWakeNet, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Y, dY, d2Y = model.fields_and_derivs(X)
    u = Y[:, 0:1]
    v = Y[:, 1:2]
    u_x = dY[:, 0:1, 0]
    u_y = dY[:, 0:1, 1]
    u_t = dY[:, 0:1, 2]
    v_x = dY[:, 1:2, 0]
    v_y = dY[:, 1:2, 1]
    v_t = dY[:, 1:2, 2]
    p_x = dY[:, 2:3, 0]
    p_y = dY[:, 2:3, 1]
    u_xx = d2Y[:, 0:1, 0]
    u_yy = d2Y[:, 0:1, 1]
    v_xx = d2Y[:, 1:2, 0]
    v_yy = d2Y[:, 1:2, 1]
    t = X[:, 2:3]
    if torch.any(t < b_PDE_TIME_EPS):
        raise RuntimeError('PDE residual evaluated below positive-time floor.')
    tq = torch.pow(t, 1.0 - b_Q_PHYS)
    f_u = tq * u_t + u * u_x + v * u_y + p_x - b_NU * (u_xx + u_yy)
    f_v = tq * v_t + u * v_x + v * v_y + p_y - b_NU * (v_xx + v_yy)
    f_c = u_x + v_y
    return (f_u, f_v, f_c)

def b_data_loss(model: b_OneHiddenWakeNet, X: torch.Tensor, u: torch.Tensor, v: torch.Tensor, u_scale: float, v_scale: float) -> torch.Tensor:
    Y = model(X)
    up = Y[:, 0:1]
    vp = Y[:, 1:2]
    lu = torch.mean(((up - u) / u_scale) ** 2)
    lv = torch.mean(((vp - v) / v_scale) ** 2)
    return 0.5 * (lu + lv)

def b_pde_losses(model: b_OneHiddenWakeNet, X_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    fu, fv, fc = b_pde_residual(model, X_f)
    lm = torch.mean(fu ** 2 + fv ** 2)
    lc = torch.mean(fc ** 2)
    rmag = torch.sqrt(fu.detach() ** 2 + fv.detach() ** 2 + fc.detach() ** 2).reshape(-1)
    return (lm, lc, rmag)

def b_pde_weight(k: int) -> float:
    if k <= b_PREFIT_END:
        return 0.0
    if k < b_RAMP_END:
        return float(k - b_PREFIT_END) / float(b_RAMP_END - b_PREFIT_END)
    return 1.0

@dataclass
class b_TrainResult:
    method: str
    params: int
    cpu_s: float
    best_iter: int
    best_fixed_loss: float
    final_fixed_loss: float
    n_tol: str
    history: List[Dict[str, float]]
    best_state: Dict[str, torch.Tensor]

def b_fixed_objective(model: b_OneHiddenWakeNet, data: b_WakeData, X_fixed: torch.Tensor) -> Tuple[float, float, float, float]:
    with torch.no_grad():
        ld = b_data_loss(model, b_tensor(data.X_obs), b_tensor(data.u_obs_train), b_tensor(data.v_obs_train), data.u_scale, data.v_scale)
        lm, lc, _ = b_pde_losses(model, X_fixed)
        total = b_DATA_WEIGHT * ld + b_MOM_WEIGHT * lm + b_CONT_WEIGHT * lc
    return (float(total), float(ld), float(lm), float(lc))

def b_train_method(method: str, model: b_OneHiddenWakeNet, data: b_WakeData, idx_f_initial: np.ndarray, idx_fixed: np.ndarray, iters: int) -> b_TrainResult:
    if method not in (b_METHOD_STANDARD, b_METHOD_R3):
        raise ValueError(f'Unsupported method: {method}')
    use_r3 = method == b_METHOD_R3
    model.to(b_DEVICE)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=b_ADAM_LR)
    rng_batch = np.random.RandomState(b_SEED + 500)
    rng_coll = np.random.RandomState(b_SEED + 700)
    idx_f = np.asarray(idx_f_initial, dtype=np.int64).copy()
    X_f = b_tensor(b_flat_indices_to_coords(idx_f, data.X_star, data.t_star))
    X_fixed = b_tensor(b_flat_indices_to_coords(idx_fixed, data.X_star, data.t_star))
    n_obs = data.X_obs.shape[0]
    obs_batch = min(b_OBS_BATCH, n_obs)
    best_loss = math.inf
    best_iter = 0
    best_state = None
    n_tol_int: Optional[int] = None
    history: List[Dict[str, float]] = []
    f0, d0, m0, c0 = b_fixed_objective(model, data, X_fixed)
    history.append({'iteration': 0.0, 'train_loss': math.nan, 'data_loss': d0, 'momentum_loss': m0, 'continuity_loss': c0, 'fixed_loss': f0, 'pde_weight': 0.0, 'lr': b_ADAM_LR})
    tic = time.perf_counter()
    for k in range(1, iters + 1):
        lam = b_pde_weight(k)
        ib = rng_batch.choice(n_obs, obs_batch, replace=False)
        Xb = b_tensor(data.X_obs[ib])
        ub = b_tensor(data.u_obs_train[ib])
        vb = b_tensor(data.v_obs_train[ib])
        optimizer.zero_grad(set_to_none=True)
        ld = b_data_loss(model, Xb, ub, vb, data.u_scale, data.v_scale)
        if lam > 0.0:
            lm, lc, rmag = b_pde_losses(model, X_f)
        else:
            lm = torch.zeros((), dtype=b_DTYPE, device=b_DEVICE)
            lc = torch.zeros((), dtype=b_DTYPE, device=b_DEVICE)
            rmag = torch.empty(0, dtype=b_DTYPE, device=b_DEVICE)
        loss = b_DATA_WEIGHT * ld + lam * (b_MOM_WEIGHT * lm + b_CONT_WEIGHT * lc)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), b_CLIP_VALUE)
        optimizer.step()
        if use_r3 and lam > 0.0:
            rv = rmag.cpu().numpy()
            keep = rv > rv.mean()
            retained = idx_f[keep]
            n_new = b_N_F - retained.size
            fresh = b_sample_pde_flat_indices(n_new, data, rng_coll) if n_new > 0 else np.empty(0, dtype=np.int64)
            idx_f = np.concatenate([retained, fresh]).astype(np.int64)
            if idx_f.size != b_N_F:
                raise RuntimeError('R3 changed collocation-set size.')
            X_f = b_tensor(b_flat_indices_to_coords(idx_f, data.X_star, data.t_star))
        do_check = k % b_CHECK_EVERY == 0 or k == iters or k == b_RAMP_END
        if do_check:
            fval, fd, fm, fc = b_fixed_objective(model, data, X_fixed)
            history.append({'iteration': float(k), 'train_loss': float(loss.detach()), 'data_loss': fd, 'momentum_loss': fm, 'continuity_loss': fc, 'fixed_loss': fval, 'pde_weight': lam, 'lr': b_ADAM_LR})
            if k >= b_RAMP_END:
                if fval < best_loss:
                    best_loss = fval
                    best_iter = k
                    best_state = copy.deepcopy(model.state_dict())
                if n_tol_int is None and fval <= b_TOL:
                    n_tol_int = k
            if k % b_PRINT_EVERY == 0 or k == iters or k == b_RAMP_END:
                stage = 'prefit' if k <= b_PREFIT_END else 'ramp' if k < b_RAMP_END else 'full'
                print(f'[{method}] Iter {k:6d} | {stage:6s} | lambda={lam:.3f} | batch={float(loss.detach()):.4e} | fixed={fval:.4e} | data={fd:.3e} | mom={fm:.3e} | cont={fc:.3e}')
    cpu_s = time.perf_counter() - tic
    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
        best_loss = history[-1]['fixed_loss']
        best_iter = iters
    final_fixed = history[-1]['fixed_loss']
    model.load_state_dict(best_state)
    return b_TrainResult(method=method, params=b_count_params(model), cpu_s=cpu_s, best_iter=best_iter, best_fixed_loss=float(best_loss), final_fixed_loss=float(final_fixed), n_tol=str(n_tol_int) if n_tol_int is not None else f'>{iters}', history=history, best_state=copy.deepcopy(best_state))

def b_predict_batched(model: b_OneHiddenWakeNet, X_np: np.ndarray, batch: int=8192) -> np.ndarray:
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, X_np.shape[0], batch):
            out.append(model(b_tensor(X_np[i:i + batch])).cpu().numpy())
    return np.vstack(out)

def b_heldout_velocity_metrics(model: b_OneHiddenWakeNet, data: b_WakeData) -> Dict[str, float]:
    idx = data.test_idx_eval
    X = b_flat_indices_to_coords(idx, data.X_star, data.t_star)
    u, v, _ = b_flat_indices_to_uvp(idx, data.U_star, data.P_star)
    pred = b_predict_batched(model, X)
    du = pred[:, 0:1] - u
    dv = pred[:, 1:2] - v
    point_e = np.sqrt(du[:, 0] ** 2 + dv[:, 0] ** 2)
    e_inf = float(np.max(point_e))
    e2 = float(np.sqrt(np.mean(du ** 2 + dv ** 2)))
    rel = b_safe_rel_l2(float(np.linalg.norm(np.column_stack([du[:, 0], dv[:, 0]]))), float(np.linalg.norm(np.column_stack([u[:, 0], v[:, 0]]))))
    return {'E_inf': e_inf, 'E2': e2, 'RelE2': rel, 'n_test': int(idx.size)}

def b_residual_metric(model: b_OneHiddenWakeNet, data: b_WakeData, n_eval: int=b_N_RES_EVAL) -> float:
    rng = np.random.RandomState(b_SEED + 999)
    ids = b_sample_pde_flat_indices(n_eval, data, rng)
    X = b_tensor(b_flat_indices_to_coords(ids, data.X_star, data.t_star))
    model.eval()
    with torch.no_grad():
        fu, fv, fc = b_pde_residual(model, X)
        val = torch.sqrt(torch.mean(fu ** 2 + fv ** 2 + fc ** 2))
    return float(val)

def b_save_history(path: Path, hist: List[Dict[str, float]]) -> None:
    keys = ['iteration', 'train_loss', 'data_loss', 'momentum_loss', 'continuity_loss', 'fixed_loss', 'pde_weight', 'lr']
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in hist:
            w.writerow({k: row.get(k, math.nan) for k in keys})

# Proposed shared-bias method
p_DTYPE = torch.float64
p_DEVICE = torch.device('cpu')
p_SEED = 1234
p_SHARED_INIT_SEED = p_SEED + 20
p_SHARED_BIAS_INIT = 0.0
p_NU = 0.01
p_Q_PHYS = 0.7
p_N_OBS = 5000
p_N_F = 384
p_N_FIXED_F = 1024
p_N_RES_EVAL = 4096
p_N_TEST_EVAL = 50000
p_OBS_BATCH = 1024
p_SOURCE_TAU_WINDOW_END = 6.3
p_PDE_TIME_EPS = 0.0001
p_ITERS = 15000
p_PREFIT_END = 1500
p_RAMP_END = 3000
p_REFRESH_EVERY = 200
p_CHECK_EVERY = 250
p_PRINT_EVERY = 500
p_DATA_WEIGHT_PREFIT = 10.0
p_DATA_WEIGHT_FULL = 10.0
p_MOM_WEIGHT = 1.0
p_CONT_WEIGHT = 1.0
p_TAIL_DATA_WEIGHT = 0.1
p_TAIL_FRACTION = 0.1
p_RIDGE_REL = 0.001
p_PRESSURE_INIT_POINTS = 4096
p_RAR_CANDIDATES = 4096
p_RAR_HARD_FRACTION = 0.5
p_CLIP_VALUE = 10.0
p_PROJ_POINTS = 4096
p_PROJ_CONT_WEIGHTS = (2.0, 8.0, 32.0, 128.0)
p_PROJ_ANCHORS = (0.1, 0.01, 0.001)
p_PROJ_DATA_TOL = 0.01
p_PROJ_TAIL_TOL = 0.0
p_PROJ_MIN_PHYS_REDUCTION = 0.1
p_ADAM_END = 12000
p_VCFGD_UPDATES = p_ITERS - p_ADAM_END
p_ADAM_LR = 0.001
p_ALPHA0 = 0.7
p_ETA = 0.001
p_EPS_SMOOTH = 1e-08
p_EXPECTED_ALPHA_LAST = 0.9979784137517573
p_RHO = 0.0016671890630210403
p_VCFGD_BACKTRACK_FACTOR = 0.5
p_VCFGD_BACKTRACK_MAX = 6
p_VCFGD_ACCEPT_TOL = 1e-10
p_REFINE_DATA_REL_WEIGHT = 0.15
p_REFINE_MOM_REL_WEIGHT = 1.0
p_REFINE_CONT_REL_WEIGHT = 0.25
p_REFINE_DATA_CAP = 1.25
p_REFINE_TAIL_CAP = 1.1
p_H_SHARED = 254
p_N_FEATURES = 7
p_N_FOURIER_PAIRS = 2
p_EXPECTED_PARAMS = 2544
p_FOURIER_SEED = 2026
p_FOURIER_SCALE = 1.0
p_EXPECTED_U_SCALE = 0.2848609
p_EXPECTED_V_SCALE = 0.2732195
p_EXPECTED_P_SCALE = 0.8948317
p_SCALE_AUDIT_TOL = 5e-07
p_DATA_URL = 'https://github.com/maziarraissi/PINNs/raw/refs/heads/master/main/Data/cylinder_nektar_wake.mat'

def p_set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)

def p_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=p_DTYPE, device=p_DEVICE)

def p_count_params(model: nn.Module) -> int:
    return sum((p.numel() for p in model.parameters() if p.requires_grad))

def p_maybe_download(path: Path) -> Path:
    if path.exists():
        return path
    print(f'Dataset not found at: {path}')
    print('Downloading the original public cylinder-wake file...')
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(p_DATA_URL, path)
    except Exception as exc:
        raise RuntimeError(f'Automatic download failed. Place cylinder_nektar_wake.mat beside this script or pass --data. Original error: {exc}') from exc
    print(f'Downloaded: {path}')
    return path

def p_sha12(a: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()[:12]

def p_safe_rel_l2(num: float, den: float) -> float:
    return float(num / max(den, 1e-30))

@dataclass
class p_WakeData:
    X_star: np.ndarray
    source_tau_star: np.ndarray
    t_star: np.ndarray
    U_star: np.ndarray
    P_star: np.ndarray
    n_space: int
    n_time: int
    n_total: int
    xyz_lb: np.ndarray
    xyz_ub: np.ndarray
    obs_idx: np.ndarray
    X_obs: np.ndarray
    u_obs_train: np.ndarray
    v_obs_train: np.ndarray
    u_mean: float
    v_mean: float
    u_scale: float
    v_scale: float
    p_scale: float
    test_idx_eval: np.ndarray
    pde_valid_idx: np.ndarray

def p__normalize_loaded_shapes(X_star: np.ndarray, t_star: np.ndarray, U_star: np.ndarray, P_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_star = np.asarray(X_star, dtype=np.float64)
    t_star = np.asarray(t_star, dtype=np.float64).reshape(-1)
    U_star = np.asarray(U_star, dtype=np.float64)
    P_star = np.asarray(P_star, dtype=np.float64)
    if X_star.ndim != 2 or X_star.shape[1] != 2:
        raise ValueError(f'Expected X_star shape (N,2); got {X_star.shape}')
    N = X_star.shape[0]
    T = t_star.size
    if U_star.shape == (N, 2, T):
        pass
    elif U_star.shape == (N, T, 2):
        U_star = np.transpose(U_star, (0, 2, 1))
    elif U_star.shape == (T, N, 2):
        U_star = np.transpose(U_star, (1, 2, 0))
    else:
        raise ValueError(f'Could not interpret U_star shape {U_star.shape}')
    if P_star.shape == (N, T):
        pass
    elif P_star.shape == (T, N):
        P_star = P_star.T
    else:
        P_star = np.squeeze(P_star)
        if P_star.shape == (T, N):
            P_star = P_star.T
        if P_star.shape != (N, T):
            raise ValueError(f'Could not interpret p_star shape {P_star.shape}')
    return (X_star, t_star, U_star, P_star)

def p_flat_indices_to_coords(idx: np.ndarray, X_star: np.ndarray, t_star: np.ndarray) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    T = t_star.size
    i_space = idx // T
    i_time = idx % T
    return np.column_stack([X_star[i_space, 0], X_star[i_space, 1], t_star[i_time]]).astype(np.float64)

def p_flat_indices_to_uvp(idx: np.ndarray, U_star: np.ndarray, P_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    T = U_star.shape[2]
    i_space = idx // T
    i_time = idx % T
    u = U_star[i_space, 0, i_time][:, None]
    v = U_star[i_space, 1, i_time][:, None]
    p = P_star[i_space, i_time][:, None]
    return (u, v, p)

def p_load_wake(path: Path, n_test_eval: int) -> p_WakeData:
    mat = scipy.io.loadmat(path)
    needed = ('X_star', 't', 'U_star', 'p_star')
    missing = [k for k in needed if k not in mat]
    if missing:
        raise KeyError(f'Dataset is missing keys: {missing}')
    X_star, source_tau_star, U_star, P_star = p__normalize_loaded_shapes(mat['X_star'], mat['t'], mat['U_star'], mat['p_star'])
    keep_t = source_tau_star <= p_SOURCE_TAU_WINDOW_END + 1e-12
    source_tau_star = source_tau_star[keep_t]
    U_star = U_star[:, :, keep_t]
    P_star = P_star[:, keep_t]
    if source_tau_star.size != 64:
        raise RuntimeError(f'Expected 64 source snapshots in tau<=6.3; got {source_tau_star.size}.')
    if abs(float(source_tau_star[0])) > 1e-14:
        raise RuntimeError('Expected source time to begin at tau=0.')
    t_star = np.power(p_Q_PHYS * source_tau_star, 1.0 / p_Q_PHYS)
    N = X_star.shape[0]
    T = t_star.size
    total = N * T
    if N != 5000 or total != 320000:
        raise RuntimeError(f'Expected N=5000, T=64, total=320000; got N={N}, T={T}, total={total}.')
    bounds = np.array([X_star[:, 0].min(), X_star[:, 0].max(), X_star[:, 1].min(), X_star[:, 1].max()])
    if np.max(np.abs(bounds - np.array([1.0, 8.0, -2.0, 2.0]))) > 1e-10:
        raise RuntimeError(f'Unexpected cylinder-wake spatial bounds: {bounds}')
    positive_time_mask = t_star >= p_PDE_TIME_EPS
    pde_valid_idx = np.flatnonzero(np.tile(positive_time_mask, N)).astype(np.int64)
    if pde_valid_idx.size != 315000:
        raise RuntimeError(f'Expected 315000 positive-time PDE states; got {pde_valid_idx.size}.')
    xyz_lb = np.array([1.0, -2.0, t_star.min()], dtype=np.float64)
    xyz_ub = np.array([8.0, 2.0, t_star.max()], dtype=np.float64)
    rng_obs = np.random.RandomState(p_SEED)
    obs_idx = rng_obs.choice(total, p_N_OBS, replace=False).astype(np.int64)
    X_obs = p_flat_indices_to_coords(obs_idx, X_star, t_star)
    u_train, v_train, _ = p_flat_indices_to_uvp(obs_idx, U_star, P_star)
    u_mean = float(np.mean(u_train))
    v_mean = float(np.mean(v_train))
    u_scale = max(float(np.std(u_train)), 1e-12)
    v_scale = max(float(np.std(v_train)), 1e-12)
    p_scale = max(float(np.mean(u_train ** 2 + v_train ** 2)), 1e-12)
    all_idx = np.arange(total, dtype=np.int64)
    mask = np.ones(total, dtype=bool)
    mask[obs_idx] = False
    held = all_idx[mask]
    rng_test = np.random.RandomState(p_SEED + 888)
    if n_test_eval >= held.size:
        test_idx_eval = held
    else:
        test_idx_eval = rng_test.choice(held, n_test_eval, replace=False).astype(np.int64)
    return p_WakeData(X_star=X_star, source_tau_star=source_tau_star, t_star=t_star, U_star=U_star, P_star=P_star, n_space=N, n_time=T, n_total=total, xyz_lb=xyz_lb, xyz_ub=xyz_ub, obs_idx=obs_idx, X_obs=X_obs, u_obs_train=u_train, v_obs_train=v_train, u_mean=u_mean, v_mean=v_mean, u_scale=u_scale, v_scale=v_scale, p_scale=p_scale, test_idx_eval=test_idx_eval, pde_valid_idx=pde_valid_idx)

def p_sample_pde_flat_indices(n: int, data: p_WakeData, rng: np.random.RandomState) -> np.ndarray:
    replace = n > data.pde_valid_idx.size
    return rng.choice(data.pde_valid_idx, n, replace=replace).astype(np.int64)

class p_FeatureMap(nn.Module):

    def __init__(self, lb: np.ndarray, ub: np.ndarray):
        super().__init__()
        lb_t = p_tensor(lb.reshape(1, 3))
        ub_t = p_tensor(ub.reshape(1, 3))
        self.register_buffer('z_scale', 2.0 / (ub_t - lb_t))
        self.register_buffer('z_shift', -1.0 - lb_t * (2.0 / (ub_t - lb_t)))
        rng = np.random.RandomState(p_FOURIER_SEED)
        B = p_FOURIER_SCALE * rng.normal(size=(p_N_FOURIER_PAIRS, 3))
        self.register_buffer('B', p_tensor(B))

    @property
    def out_dim(self) -> int:
        return 7

    def eval_with_derivs(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = X * self.z_scale + self.z_shift
        theta = z @ self.B.T
        s = torch.sin(theta)
        c = torch.cos(theta)
        phi = torch.cat([z, s, c], dim=1)
        n = X.shape[0]
        dphi = torch.zeros((n, 7, 3), dtype=p_DTYPE, device=p_DEVICE)
        d2phi = torch.zeros_like(dphi)
        for q in range(3):
            dphi[:, q, q] = self.z_scale[0, q]
        theta_q = self.B * self.z_scale
        for q in range(3):
            tq = theta_q[:, q].reshape(1, -1)
            dphi[:, 3:5, q] = c * tq
            dphi[:, 5:7, q] = -s * tq
            d2phi[:, 3:5, q] = -s * tq ** 2
            d2phi[:, 5:7, q] = -c * tq ** 2
        return (phi, dphi, d2phi)

class p_SharedBiasWakeNet(nn.Module):

    def __init__(self, data: p_WakeData):
        super().__init__()
        self.feature_map = p_FeatureMap(data.xyz_lb, data.xyz_ub)
        self.width = p_H_SHARED
        self.register_buffer('output_shift', p_tensor(np.array([data.u_mean, data.v_mean, 0.0]).reshape(1, 3)))
        self.register_buffer('output_scale', p_tensor(np.array([data.u_scale, data.v_scale, data.p_scale]).reshape(1, 3)))
        g = torch.Generator(device='cpu')
        g.manual_seed(p_SHARED_INIT_SEED)
        d = self.feature_map.out_dim
        self.W1 = nn.Parameter(torch.randn(d, p_H_SHARED, generator=g, dtype=p_DTYPE) / math.sqrt(float(d)))
        self.b1 = nn.Parameter(torch.full((1,), p_SHARED_BIAS_INIT, dtype=p_DTYPE))
        self.W2 = nn.Parameter(torch.randn(p_H_SHARED, 3, generator=g, dtype=p_DTYPE) / math.sqrt(float(p_H_SHARED)))
        self.b2 = nn.Parameter(torch.zeros(3, dtype=p_DTYPE))

    def normalized_output(self, X: torch.Tensor) -> torch.Tensor:
        phi, _, _ = self.feature_map.eval_with_derivs(X)
        h = torch.tanh(phi @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        z = self.normalized_output(X)
        return self.output_shift + self.output_scale * z

    def fields_and_derivs(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        phi, dphi, d2phi = self.feature_map.eval_with_derivs(X)
        a = phi @ self.W1 + self.b1
        h = torch.tanh(a)
        hp = 1.0 - h * h
        hpp = -2.0 * h * hp
        z = h @ self.W2 + self.b2
        Y = self.output_shift + self.output_scale * z
        n = X.shape[0]
        dY = torch.empty((n, 3, 3), dtype=p_DTYPE, device=p_DEVICE)
        d2Y = torch.empty_like(dY)
        for c in range(3):
            a_c = dphi[:, :, c] @ self.W1
            a_cc = d2phi[:, :, c] @ self.W1
            h_c = hp * a_c
            h_cc = hpp * a_c ** 2 + hp * a_cc
            dY[:, :, c] = h_c @ self.W2 * self.output_scale
            d2Y[:, :, c] = h_cc @ self.W2 * self.output_scale
        return (Y, dY, d2Y)

def p_pde_residual(model: p_SharedBiasWakeNet, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Y, dY, d2Y = model.fields_and_derivs(X)
    u = Y[:, 0:1]
    v = Y[:, 1:2]
    u_x = dY[:, 0:1, 0]
    u_y = dY[:, 0:1, 1]
    u_t = dY[:, 0:1, 2]
    v_x = dY[:, 1:2, 0]
    v_y = dY[:, 1:2, 1]
    v_t = dY[:, 1:2, 2]
    p_x = dY[:, 2:3, 0]
    p_y = dY[:, 2:3, 1]
    u_xx = d2Y[:, 0:1, 0]
    u_yy = d2Y[:, 0:1, 1]
    v_xx = d2Y[:, 1:2, 0]
    v_yy = d2Y[:, 1:2, 1]
    t = X[:, 2:3]
    if torch.any(t < p_PDE_TIME_EPS):
        raise RuntimeError('PDE residual evaluated at or below forbidden t=0 endpoint.')
    tq = torch.pow(t, 1.0 - p_Q_PHYS)
    fu = tq * u_t + u * u_x + v * u_y + p_x - p_NU * (u_xx + u_yy)
    fv = tq * v_t + u * v_x + v * v_y + p_y - p_NU * (v_xx + v_yy)
    fc = u_x + v_y
    return (fu, fv, fc)

def p__mse_plus_tail(residual: torch.Tensor) -> torch.Tensor:
    return torch.mean(residual.reshape(-1) ** 2)

def p_data_loss(model: p_SharedBiasWakeNet, X: torch.Tensor, u: torch.Tensor, v: torch.Tensor, u_scale: float, v_scale: float) -> torch.Tensor:
    Y = model(X)
    ru = (Y[:, 0:1] - u) / u_scale
    rv = (Y[:, 1:2] - v) / v_scale
    lu = p__mse_plus_tail(ru)
    lv = p__mse_plus_tail(rv)
    return 0.5 * (lu + lv)

def p_training_data_loss(model: p_SharedBiasWakeNet, X: torch.Tensor, u: torch.Tensor, v: torch.Tensor, u_scale: float, v_scale: float) -> torch.Tensor:
    """Normalized MSE plus a mild training-only upper-tail penalty."""
    Y = model(X)
    ru = (Y[:, 0:1] - u) / u_scale
    rv = (Y[:, 1:2] - v) / v_scale
    per = 0.5 * (ru[:, 0] ** 2 + rv[:, 0] ** 2)
    base = torch.mean(per)
    if p_TAIL_DATA_WEIGHT <= 0.0 or per.numel() < 2:
        return base
    k = max(1, int(math.ceil(p_TAIL_FRACTION * per.numel())))
    tail = torch.topk(per, k=k, largest=True, sorted=False).values.mean()
    return base + p_TAIL_DATA_WEIGHT * tail

def p_stratified_observation_batch(data: p_WakeData, rng: np.random.RandomState, batch_size: int=p_OBS_BATCH) -> np.ndarray:
    """Return local observation-row indices balanced across all 64 snapshots."""
    if batch_size >= data.obs_idx.size:
        return np.arange(data.obs_idx.size, dtype=np.int64)
    if batch_size % data.n_time != 0:
        raise RuntimeError('OBS_BATCH must be divisible by the 64 source snapshots.')
    per_time = batch_size // data.n_time
    obs_time = data.obs_idx % data.n_time
    parts = []
    for j in range(data.n_time):
        loc = np.flatnonzero(obs_time == j)
        if loc.size == 0:
            raise RuntimeError(f'No training observation is available at snapshot {j}.')
        parts.append(rng.choice(loc, per_time, replace=loc.size < per_time))
    idx = np.concatenate(parts).astype(np.int64)
    rng.shuffle(idx)
    return idx

def p_pde_losses(model: p_SharedBiasWakeNet, X_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    fu, fv, fc = p_pde_residual(model, X_f)
    lm = torch.mean(fu ** 2 + fv ** 2)
    lc = torch.mean(fc ** 2)
    return (lm, lc)

def p_pde_weight(k: int) -> float:
    if k <= p_PREFIT_END:
        return 0.0
    if k < p_RAMP_END:
        return float(k - p_PREFIT_END) / float(p_RAMP_END - p_PREFIT_END)
    return 1.0

def p_data_weight(k: int) -> float:
    if k <= p_PREFIT_END:
        return p_DATA_WEIGHT_PREFIT
    if k < p_RAMP_END:
        frac = float(k - p_PREFIT_END) / float(p_RAMP_END - p_PREFIT_END)
        return p_DATA_WEIGHT_PREFIT + frac * (p_DATA_WEIGHT_FULL - p_DATA_WEIGHT_PREFIT)
    return p_DATA_WEIGHT_FULL

def p_alpha_vcfgd(k0: int) -> float:
    return 1.0 - (1.0 - p_ALPHA0) * math.exp(-p_RHO * float(k0))

def p_published_vcfgd_step(model: nn.Module, k0: int) -> Tuple[float, float]:
    """One published componentwise vCFGD update with disclosed global clipping."""
    params = tuple((p for p in model.parameters() if p.requires_grad))
    grad_norm_before_clip = float(torch.nn.utils.clip_grad_norm_(params, p_CLIP_VALUE).detach().cpu())
    alpha = p_alpha_vcfgd(k0)
    exponent = 1.0 - alpha
    with torch.no_grad():
        for p in params:
            if p.grad is None:
                continue
            scale = torch.pow(torch.abs(p) + p_EPS_SMOOTH, exponent)
            p.add_(scale * p.grad, alpha=-p_ETA)
    return (alpha, grad_norm_before_clip)

def p_verify_time_map(data: p_WakeData) -> Dict[str, float]:
    tau_back = np.power(data.t_star, p_Q_PHYS) / p_Q_PHYS
    roundtrip = float(np.max(np.abs(tau_back - data.source_tau_star)))
    t = torch.tensor([[0.03], [0.2], [1.0], [3.0], [float(data.t_star[-1])]], dtype=p_DTYPE, device=p_DEVICE, requires_grad=True)
    tau = torch.pow(t, p_Q_PHYS) / p_Q_PHYS
    G = torch.sin(tau) + 0.25 * tau ** 3
    G_t = torch.autograd.grad(G, t, torch.ones_like(G))[0]
    lhs = torch.pow(t, 1.0 - p_Q_PHYS) * G_t
    rhs = torch.cos(tau) + 0.75 * tau ** 2
    chain = float(torch.max(torch.abs(lhs - rhs)).detach().cpu())
    if roundtrip > 5e-12 or chain > 5e-12:
        raise RuntimeError(f'Conformable time-map audit failed: roundtrip={roundtrip:.3e}, chain={chain:.3e}')
    return {'time_map_roundtrip_max_abs': roundtrip, 'conformable_chain_rule_max_abs': chain, 'source_tau_max': float(data.source_tau_star[-1]), 'transformed_t_max': float(data.t_star[-1]), 'min_positive_pde_time': float(data.t_star[1])}

def p_verify_analytic_derivatives(model: p_SharedBiasWakeNet, data: p_WakeData) -> float:
    rng = np.random.RandomState(p_SEED + 321)
    idx = p_sample_pde_flat_indices(5, data, rng)
    X_np = p_flat_indices_to_coords(idx, data.X_star, data.t_star)
    X = p_tensor(X_np).clone().detach().requires_grad_(True)
    Y_auto = model(X)
    d1_auto = []
    d2_auto = []
    for j in range(3):
        yj = Y_auto[:, j:j + 1]
        gj = torch.autograd.grad(yj, X, torch.ones_like(yj), create_graph=True, retain_graph=True)[0]
        d1_auto.append(gj)
        row = []
        for c in range(3):
            gc = gj[:, c:c + 1]
            g2 = torch.autograd.grad(gc, X, torch.ones_like(gc), create_graph=False, retain_graph=True)[0][:, c:c + 1]
            row.append(g2)
        d2_auto.append(torch.cat(row, dim=1))
    d1_auto_t = torch.stack(d1_auto, dim=1)
    d2_auto_t = torch.stack(d2_auto, dim=1)
    Y_exact, d1_exact, d2_exact = model.fields_and_derivs(X.detach())
    err = max(float(torch.max(torch.abs(Y_exact.detach() - Y_auto.detach())).cpu()), float(torch.max(torch.abs(d1_exact.detach() - d1_auto_t.detach())).cpu()), float(torch.max(torch.abs(d2_exact.detach() - d2_auto_t.detach())).cpu()))
    if err > 5e-10:
        raise RuntimeError(f'Analytic derivative audit failed: {err:.3e}')
    return err

def p_audit_full_protocol(model: p_SharedBiasWakeNet, data: p_WakeData, idx_f_initial: np.ndarray, idx_fixed: np.ndarray, strict_scales: bool=True) -> Dict[str, bool]:
    alpha_last = p_alpha_vcfgd(p_VCFGD_UPDATES - 1)
    overlap = np.intersect1d(data.obs_idx, data.test_idx_eval).size
    checks = {'q_is_0p7': abs(p_Q_PHYS - 0.7) < 1e-15, 'nu_is_0p01': abs(p_NU - 0.01) < 1e-15, 'feature_dimension_is_7': model.feature_map.out_dim == 7, 'shared_width_is_254': model.width == 254, 'one_scalar_hidden_bias': model.b1.numel() == 1, 'params_equal_2544': p_count_params(model) == p_EXPECTED_PARAMS, 'trainable_blocks_exact': tuple((name for name, p in model.named_parameters() if p.requires_grad)) == ('W1', 'b1', 'W2', 'b2'), 'adam_stage_is_12000': p_ADAM_END == 12000, 'vcfgd_stage_is_3000': p_VCFGD_UPDATES == 3000, 'adam_lr_is_1e_3': abs(p_ADAM_LR - 0.001) < 1e-15, 'alpha0_is_0p7': abs(p_ALPHA0 - 0.7) < 1e-15, 'vcfgd_eta_is_1e_3': abs(p_ETA - 0.001) < 1e-15, 'eps_smooth_is_1e_8': abs(p_EPS_SMOOTH - 1e-08) < 1e-20, 'terminal_alpha_match': abs(alpha_last - p_EXPECTED_ALPHA_LAST) < 2e-13, 'alpha_increases': p_alpha_vcfgd(1) > p_alpha_vcfgd(0), 'data_weight_is_10': abs(p_DATA_WEIGHT_FULL - 10.0) < 1e-15, 'tail_penalty_is_mild': abs(p_TAIL_DATA_WEIGHT - 0.1) < 1e-15 and abs(p_TAIL_FRACTION - 0.1) < 1e-15, 'one_guarded_transition_projection': p_PROJ_POINTS == 4096 and p_PROJ_DATA_TOL == 0.01 and (p_PROJ_TAIL_TOL == 0.0), 'prefit_is_1500': p_PREFIT_END == 1500, 'ramp_end_is_3000': p_RAMP_END == 3000, 'refresh_every_200': p_REFRESH_EVERY == 200, 'clip_is_10': abs(p_CLIP_VALUE - 10.0) < 1e-15, 'obs_batch_is_1024': p_OBS_BATCH == 1024, 'obs_batch_balances_64_snapshots': p_OBS_BATCH % 64 == 0, 'ridge_warm_start_enabled': p_RIDGE_REL > 0.0, 'uniform_positive_time_refresh': p_REFRESH_EVERY == 200, 'vcfgd_backtracking_enabled': p_VCFGD_BACKTRACK_MAX >= 1 and 0.0 < p_VCFGD_BACKTRACK_FACTOR < 1.0, 'constrained_physics_refinement': abs(p_REFINE_DATA_REL_WEIGHT - 0.15) < 1e-15 and abs(p_REFINE_MOM_REL_WEIGHT - 1.0) < 1e-15 and (abs(p_REFINE_CONT_REL_WEIGHT - 0.25) < 1e-15), 'training_only_refinement_guards': abs(p_REFINE_DATA_CAP - 1.25) < 1e-15 and abs(p_REFINE_TAIL_CAP - 1.1) < 1e-15, 'active_pde_is_384': p_N_F == 384, 'budget_is_15000': p_ITERS == 15000, 'obs_test_overlap_zero': overlap == 0, 'initial_collocation_positive_time': bool(np.all(p_flat_indices_to_coords(idx_f_initial, data.X_star, data.t_star)[:, 2] >= p_PDE_TIME_EPS)), 'fixed_collocation_positive_time': bool(np.all(p_flat_indices_to_coords(idx_fixed, data.X_star, data.t_star)[:, 2] >= p_PDE_TIME_EPS)), 'u_scale_matches_handoff': not strict_scales or abs(data.u_scale - p_EXPECTED_U_SCALE) <= p_SCALE_AUDIT_TOL, 'v_scale_matches_handoff': not strict_scales or abs(data.v_scale - p_EXPECTED_V_SCALE) <= p_SCALE_AUDIT_TOL, 'p_scale_matches_handoff': not strict_scales or abs(data.p_scale - p_EXPECTED_P_SCALE) <= p_SCALE_AUDIT_TOL}
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError('FINAL hybrid protocol audit failed: ' + ', '.join(failed))
    return checks

def p__ridge_solve(A: np.ndarray, Y: np.ndarray, rel: float=p_RIDGE_REL, bias_column: bool=False) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    gram = A.T @ A
    scale = float(np.trace(gram) / max(1, gram.shape[0]))
    lam = max(rel * scale, 1e-12)
    reg = np.eye(gram.shape[0], dtype=np.float64) * lam
    if bias_column:
        reg[-1, -1] = lam * 0.0001
    return np.linalg.solve(gram + reg, A.T @ Y)

def p__hidden_basis_and_first_derivs(model: p_SharedBiasWakeNet, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    phi, dphi, _ = model.feature_map.eval_with_derivs(X)
    a = phi @ model.W1 + model.b1
    h = torch.tanh(a)
    hp = 1.0 - h * h
    ax = dphi[:, :, 0] @ model.W1
    ay = dphi[:, :, 1] @ model.W1
    hx = hp * ax
    hy = hp * ay
    return (h, hx, hy)

def p_warm_start_output_layer(model: p_SharedBiasWakeNet, data: p_WakeData) -> Dict[str, float]:
    model.eval()
    Xo = p_tensor(data.X_obs)
    with torch.no_grad():
        h, _, _ = p__hidden_basis_and_first_derivs(model, Xo)
        A = np.column_stack([h.cpu().numpy(), np.ones((h.shape[0], 1), dtype=np.float64)])
        Zu = ((data.u_obs_train - data.u_mean) / data.u_scale).reshape(-1, 1)
        Zv = ((data.v_obs_train - data.v_mean) / data.v_scale).reshape(-1, 1)
        Z = np.column_stack([Zu[:, 0], Zv[:, 0]])
        coef = p__ridge_solve(A, Z, bias_column=True)
        model.W2[:, 0:2].copy_(p_tensor(coef[:-1, :]))
        model.b2[0:2].copy_(p_tensor(coef[-1, :]))
        model.W2[:, 2].zero_()
        model.b2[2].zero_()
    rng = np.random.RandomState(p_SEED + 411)
    idx = p_sample_pde_flat_indices(p_PRESSURE_INIT_POINTS, data, rng)
    Xp = p_tensor(p_flat_indices_to_coords(idx, data.X_star, data.t_star))
    with torch.no_grad():
        Y, dY, d2Y = model.fields_and_derivs(Xp)
        u = Y[:, 0:1]
        v = Y[:, 1:2]
        u_x = dY[:, 0:1, 0]
        u_y = dY[:, 0:1, 1]
        u_t = dY[:, 0:1, 2]
        v_x = dY[:, 1:2, 0]
        v_y = dY[:, 1:2, 1]
        v_t = dY[:, 1:2, 2]
        u_xx = d2Y[:, 0:1, 0]
        u_yy = d2Y[:, 0:1, 1]
        v_xx = d2Y[:, 1:2, 0]
        v_yy = d2Y[:, 1:2, 1]
        t = Xp[:, 2:3]
        tq = torch.pow(t, 1.0 - p_Q_PHYS)
        bu = tq * u_t + u * u_x + v * u_y - p_NU * (u_xx + u_yy)
        bv = tq * v_t + u * v_x + v * v_y - p_NU * (v_xx + v_yy)
        _, hx, hy = p__hidden_basis_and_first_derivs(model, Xp)
        A_p = torch.cat([model.output_scale[0, 2] * hx, model.output_scale[0, 2] * hy], dim=0).cpu().numpy()
        rhs_p = -torch.cat([bu, bv], dim=0).cpu().numpy()
        wp = p__ridge_solve(A_p, rhs_p, bias_column=False).reshape(-1)
        model.W2[:, 2].copy_(p_tensor(wp))
        model.b2[2].zero_()
        ld = p_data_loss(model, Xo, p_tensor(data.u_obs_train), p_tensor(data.v_obs_train), data.u_scale, data.v_scale)
        lm, lc = p_pde_losses(model, Xp)
    return {'warm_data_loss': float(ld), 'warm_momentum_loss': float(lm), 'warm_continuity_loss': float(lc)}

def p__training_tail_error(model: p_SharedBiasWakeNet, data: p_WakeData) -> float:
    """Mean normalized squared velocity error over the worst training decile."""
    Xo = p_tensor(data.X_obs)
    with torch.no_grad():
        y = model(Xo)
        ru = (y[:, 0:1] - p_tensor(data.u_obs_train)) / data.u_scale
        rv = (y[:, 1:2] - p_tensor(data.v_obs_train)) / data.v_scale
        per = 0.5 * (ru[:, 0] ** 2 + rv[:, 0] ** 2)
        kk = max(1, int(math.ceil(p_TAIL_FRACTION * per.numel())))
        return float(torch.topk(per, kk, largest=True, sorted=False).values.mean().cpu())

def p__refit_pressure_head_on_points(model: p_SharedBiasWakeNet, Xp: torch.Tensor) -> None:
    """Least-squares pressure-head refit for the current velocity field."""
    with torch.no_grad():
        Y, dY, d2Y = model.fields_and_derivs(Xp)
        u = Y[:, 0:1]
        v = Y[:, 1:2]
        u_x = dY[:, 0:1, 0]
        u_y = dY[:, 0:1, 1]
        u_t = dY[:, 0:1, 2]
        v_x = dY[:, 1:2, 0]
        v_y = dY[:, 1:2, 1]
        v_t = dY[:, 1:2, 2]
        u_xx = d2Y[:, 0:1, 0]
        u_yy = d2Y[:, 0:1, 1]
        v_xx = d2Y[:, 1:2, 0]
        v_yy = d2Y[:, 1:2, 1]
        t = Xp[:, 2:3]
        tq = torch.pow(t, 1.0 - p_Q_PHYS)
        bu = tq * u_t + u * u_x + v * u_y - p_NU * (u_xx + u_yy)
        bv = tq * v_t + u * v_x + v * v_y - p_NU * (v_xx + v_yy)
        _, hx, hy = p__hidden_basis_and_first_derivs(model, Xp)
        ps = float(model.output_scale[0, 2])
        A = torch.cat([ps * hx, ps * hy], dim=0).cpu().numpy()
        rhs = -torch.cat([bu, bv], dim=0).cpu().numpy()
        wp = p__ridge_solve(A, rhs, rel=0.00025, bias_column=False).reshape(-1)
        model.W2[:, 2].copy_(p_tensor(wp))
        model.b2[2].zero_()

def p__apply_velocity_projection_candidate(model: p_SharedBiasWakeNet, data: p_WakeData, X_fit: torch.Tensor, cont_weight: float, anchor: float) -> None:
    """Solve a linear u/v-head correction with a divergence penalty."""
    Xo = p_tensor(data.X_obs)
    with torch.no_grad():
        h_obs, _, _ = p__hidden_basis_and_first_derivs(model, Xo)
        _, hx, hy = p__hidden_basis_and_first_derivs(model, X_fit)
        h_np = h_obs.cpu().numpy()
        hx_np = hx.cpu().numpy()
        hy_np = hy.cpu().numpy()
        n_obs = h_np.shape[0]
        d1 = p_H_SHARED + 1
        d = 2 * d1
        zu = ((data.u_obs_train - data.u_mean) / data.u_scale).reshape(-1)
        zv = ((data.v_obs_train - data.v_mean) / data.v_scale).reshape(-1)
        y_now = model(Xo)
        ru = (y_now[:, 0].cpu().numpy() - data.u_obs_train.reshape(-1)) / data.u_scale
        rv = (y_now[:, 1].cpu().numpy() - data.v_obs_train.reshape(-1)) / data.v_scale
        per = 0.5 * (ru * ru + rv * rv)
        n_tail = max(1, int(math.ceil(p_TAIL_FRACTION * n_obs)))
        tail_idx = np.argpartition(per, -n_tail)[-n_tail:]
        wobs = np.ones(n_obs, dtype=np.float64)
        wobs[tail_idx] = 3.0
        H1 = np.column_stack([h_np, np.ones((n_obs, 1), dtype=np.float64)])
        G = np.zeros((d, d), dtype=np.float64)
        r = np.zeros(d, dtype=np.float64)
        Hw = H1 * np.sqrt(wobs)[:, None]
        G[:d1, :d1] += Hw.T @ Hw
        G[d1:, d1:] += Hw.T @ Hw
        r[:d1] += H1.T @ (wobs * zu)
        r[d1:] += H1.T @ (wobs * zv)
        Ac = np.zeros((X_fit.shape[0], d), dtype=np.float64)
        Ac[:, :p_H_SHARED] = float(model.output_scale[0, 0]) * hx_np
        Ac[:, d1:d1 + p_H_SHARED] = float(model.output_scale[0, 1]) * hy_np
        G += float(cont_weight) * (Ac.T @ Ac)
        beta0 = np.concatenate([model.W2[:, 0].cpu().numpy(), np.array([float(model.b2[0].cpu())]), model.W2[:, 1].cpu().numpy(), np.array([float(model.b2[1].cpu())])])
        G += float(anchor) * np.eye(d, dtype=np.float64)
        r += float(anchor) * beta0
        scale = max(float(np.trace(G) / d), 1e-12)
        G += 1e-10 * scale * np.eye(d, dtype=np.float64)
        beta = np.linalg.solve(G, r)
        model.W2[:, 0].copy_(p_tensor(beta[:p_H_SHARED]))
        model.b2[0].copy_(p_tensor(np.array(beta[p_H_SHARED])))
        off = d1
        model.W2[:, 1].copy_(p_tensor(beta[off:off + p_H_SHARED]))
        model.b2[1].copy_(p_tensor(np.array(beta[off + p_H_SHARED])))

def p_try_controlled_physics_projection(model: p_SharedBiasWakeNet, data: p_WakeData, X_fit: torch.Tensor, X_fixed: torch.Tensor) -> Tuple[bool, float, float, float, float, float, float]:
    """One training-only, fail-safe projection at the Adam -> vCFGD transition.

    Candidate output-head projections are fit on X_fit and screened on the independent
    locked X_fixed set. The best candidate is accepted only when it preserves the
    observed-velocity MSE and worst-decile training error while materially reducing
    the locked PDE residual. No held-out velocity labels are accessed.
    """
    base_state = copy.deepcopy(model.state_dict())
    _, d0, m0, c0 = p_fixed_objective(model, data, X_fixed)
    p0 = m0 + c0
    t0 = p__training_tail_error(model, data)
    best = None
    for cw in p_PROJ_CONT_WEIGHTS:
        for anchor in p_PROJ_ANCHORS:
            model.load_state_dict(base_state)
            p__apply_velocity_projection_candidate(model, data, X_fit, cw, anchor)
            p__refit_pressure_head_on_points(model, X_fit)
            _, d1, m1, c1 = p_fixed_objective(model, data, X_fixed)
            p1 = m1 + c1
            t1 = p__training_tail_error(model, data)
            data_ok = d1 <= d0 * (1.0 + p_PROJ_DATA_TOL)
            tail_ok = t1 <= t0 * (1.0 + p_PROJ_TAIL_TOL) + 1e-15
            phys_ok = p1 <= p0 * (1.0 - p_PROJ_MIN_PHYS_REDUCTION)
            if data_ok and tail_ok and phys_ok and math.isfinite(p1):
                if best is None or p1 < best[0]:
                    best = (p1, d1, t1, cw, anchor, copy.deepcopy(model.state_dict()))
    model.load_state_dict(base_state)
    if best is None:
        return (False, d0, p0, t0, d0, p0, t0)
    p1, d1, t1, cw, anchor, state = best
    model.load_state_dict(state)
    print(f'[controlled projection choice] cont_weight={cw:g} | anchor={anchor:.1e}')
    return (True, d0, p0, t0, d1, p1, t1)

def p_residual_enriched_indices(model: p_SharedBiasWakeNet, data: p_WakeData, rng: np.random.RandomState, n: int) -> np.ndarray:
    n_hard = int(round(p_RAR_HARD_FRACTION * n))
    n_rand = n - n_hard
    cand = p_sample_pde_flat_indices(p_RAR_CANDIDATES, data, rng)
    Xc = p_tensor(p_flat_indices_to_coords(cand, data.X_star, data.t_star))
    model.eval()
    with torch.no_grad():
        fu, fv, fc = p_pde_residual(model, Xc)
        score = (fu[:, 0] ** 2 + fv[:, 0] ** 2 + fc[:, 0] ** 2).cpu().numpy()
    hard_local = np.argpartition(score, -n_hard)[-n_hard:]
    hard = cand[hard_local]
    rand = p_sample_pde_flat_indices(n_rand, data, rng)
    return np.concatenate([hard, rand]).astype(np.int64)

@dataclass
class p_TrainResult:
    cpu_s: float
    selected_iter: int
    selected_fixed_loss: float
    terminal_fixed_loss: float
    selected_state: Dict[str, torch.Tensor]
    terminal_state: Dict[str, torch.Tensor]
    history: List[Dict[str, float]]
    transition_head_refresh_accepted: bool
    vcfgd_attempts: int
    vcfgd_accepted: int
    vcfgd_fallback_adam: int

def p_fixed_objective(model: p_SharedBiasWakeNet, data: p_WakeData, X_fixed: torch.Tensor) -> Tuple[float, float, float, float]:
    with torch.no_grad():
        ld = p_data_loss(model, p_tensor(data.X_obs), p_tensor(data.u_obs_train), p_tensor(data.v_obs_train), data.u_scale, data.v_scale)
        lm, lc = p_pde_losses(model, X_fixed)
        total = p_DATA_WEIGHT_FULL * ld + p_MOM_WEIGHT * lm + p_CONT_WEIGHT * lc
    return (float(total), float(ld), float(lm), float(lc))

def p__current_batch_objective_value(model: p_SharedBiasWakeNet, Xb: torch.Tensor, ub: torch.Tensor, vb: torch.Tensor, X_f: torch.Tensor, wd: float, lam: float, data: p_WakeData) -> float:
    with torch.no_grad():
        ld = p_training_data_loss(model, Xb, ub, vb, data.u_scale, data.v_scale)
        if lam > 0.0:
            lm, lc = p_pde_losses(model, X_f)
            val = wd * ld + lam * (p_MOM_WEIGHT * lm + p_CONT_WEIGHT * lc)
        else:
            val = wd * ld
    return float(val.detach().cpu())

def p_safeguarded_vcfgd_step(model: p_SharedBiasWakeNet, k0: int, Xb: torch.Tensor, ub: torch.Tensor, vb: torch.Tensor, X_f: torch.Tensor, wd: float, lam: float, data: p_WakeData) -> Tuple[bool, float, float, float, int]:
    """Attempt a published componentwise vCFGD step with backtracking.

    The direction is exactly the published componentwise conformable scaling of
    the current gradient. Only the scalar trial step is reduced when necessary.
    Acceptance uses the same training batch and current label-free PDE set.
    """
    params = tuple((p for p in model.parameters() if p.requires_grad))
    grad_norm_before_clip = float(torch.nn.utils.clip_grad_norm_(params, p_CLIP_VALUE).detach().cpu())
    alpha = p_alpha_vcfgd(k0)
    exponent = 1.0 - alpha
    with torch.no_grad():
        old = [p.detach().clone() for p in params]
        directions = []
        for p in params:
            if p.grad is None:
                directions.append(torch.zeros_like(p))
            else:
                scale = torch.pow(torch.abs(p) + p_EPS_SMOOTH, exponent)
                directions.append(scale * p.grad)
    old_obj = p__current_batch_objective_value(model, Xb, ub, vb, X_f, wd, lam, data)
    eta_try = p_ETA
    accepted = False
    used_bt = 0
    new_obj = old_obj
    for bt in range(p_VCFGD_BACKTRACK_MAX + 1):
        with torch.no_grad():
            for p, p0, d in zip(params, old, directions):
                p.copy_(p0 - eta_try * d)
        cand = p__current_batch_objective_value(model, Xb, ub, vb, X_f, wd, lam, data)
        if math.isfinite(cand) and cand <= old_obj * (1.0 + p_VCFGD_ACCEPT_TOL):
            accepted = True
            new_obj = cand
            used_bt = bt
            break
        eta_try *= p_VCFGD_BACKTRACK_FACTOR
    if not accepted:
        with torch.no_grad():
            for p, p0 in zip(params, old):
                p.copy_(p0)
        eta_try = 0.0
        used_bt = p_VCFGD_BACKTRACK_MAX + 1
    return (accepted, alpha, grad_norm_before_clip, eta_try, used_bt)

def p__refinement_batch_objective_value(model: p_SharedBiasWakeNet, Xb: torch.Tensor, ub: torch.Tensor, vb: torch.Tensor, X_f: torch.Tensor, data: p_WakeData, ref_data: float, ref_mom: float, ref_cont: float) -> float:
    """Dimensionless training-only objective for the final physics-refinement stage."""
    with torch.no_grad():
        ld = p_training_data_loss(model, Xb, ub, vb, data.u_scale, data.v_scale)
        lm, lc = p_pde_losses(model, X_f)
        val = p_REFINE_DATA_REL_WEIGHT * ld / max(ref_data, 1e-14) + p_REFINE_MOM_REL_WEIGHT * lm / max(ref_mom, 1e-14) + p_REFINE_CONT_REL_WEIGHT * lc / max(ref_cont, 1e-14)
    return float(val.detach().cpu())

def p_safeguarded_refinement_vcfgd_step(model: p_SharedBiasWakeNet, k0: int, Xb: torch.Tensor, ub: torch.Tensor, vb: torch.Tensor, X_f: torch.Tensor, data: p_WakeData, ref_data: float, ref_mom: float, ref_cont: float) -> Tuple[bool, float, float, float, int]:
    """Published componentwise vCFGD with scalar backtracking on the
    transition-normalized physics-refinement objective.

    The conformable direction itself is unchanged: the only safeguard is a
    scalar backtracking of eta if the same training-only refinement objective
    does not decrease.
    """
    params = tuple((p for p in model.parameters() if p.requires_grad))
    grad_norm_before_clip = float(torch.nn.utils.clip_grad_norm_(params, p_CLIP_VALUE).detach().cpu())
    alpha = p_alpha_vcfgd(k0)
    exponent = 1.0 - alpha
    with torch.no_grad():
        old = [p.detach().clone() for p in params]
        directions = []
        for p in params:
            if p.grad is None:
                directions.append(torch.zeros_like(p))
            else:
                scale = torch.pow(torch.abs(p) + p_EPS_SMOOTH, exponent)
                directions.append(scale * p.grad)
    old_obj = p__refinement_batch_objective_value(model, Xb, ub, vb, X_f, data, ref_data, ref_mom, ref_cont)
    eta_try = p_ETA
    accepted = False
    used_bt = 0
    for bt in range(p_VCFGD_BACKTRACK_MAX + 1):
        with torch.no_grad():
            for p, p0, d in zip(params, old, directions):
                p.copy_(p0 - eta_try * d)
        cand = p__refinement_batch_objective_value(model, Xb, ub, vb, X_f, data, ref_data, ref_mom, ref_cont)
        if math.isfinite(cand) and cand <= old_obj * (1.0 + p_VCFGD_ACCEPT_TOL):
            accepted = True
            used_bt = bt
            break
        eta_try *= p_VCFGD_BACKTRACK_FACTOR
    if not accepted:
        with torch.no_grad():
            for p, p0 in zip(params, old):
                p.copy_(p0)
        eta_try = 0.0
        used_bt = p_VCFGD_BACKTRACK_MAX + 1
    return (accepted, alpha, grad_norm_before_clip, eta_try, used_bt)

def p_try_transition_head_refresh(model: p_SharedBiasWakeNet, data: p_WakeData, X_fixed: torch.Tensor) -> Tuple[bool, float, float]:
    """Training-only linear-head refresh, accepted only if fixed objective improves."""
    before_state = copy.deepcopy(model.state_dict())
    before, _, _, _ = p_fixed_objective(model, data, X_fixed)
    p_warm_start_output_layer(model, data)
    after, _, _, _ = p_fixed_objective(model, data, X_fixed)
    if math.isfinite(after) and after < before:
        return (True, before, after)
    model.load_state_dict(before_state)
    return (False, before, before)

def p_train_full(model: p_SharedBiasWakeNet, data: p_WakeData, idx_f_initial: np.ndarray, idx_fixed: np.ndarray, iters: int, smoke_test: bool) -> p_TrainResult:
    model.train()
    tic = time.perf_counter()
    warm = p_warm_start_output_layer(model, data)
    rng_batch = np.random.RandomState(p_SEED + 500)
    rng_coll = np.random.RandomState(p_SEED + 700)
    idx_f = np.asarray(idx_f_initial, dtype=np.int64).copy()
    X_f = p_tensor(p_flat_indices_to_coords(idx_f, data.X_star, data.t_star))
    X_fixed = p_tensor(p_flat_indices_to_coords(idx_fixed, data.X_star, data.t_star))
    Xo_all = p_tensor(data.X_obs)
    uo_all = p_tensor(data.u_obs_train)
    vo_all = p_tensor(data.v_obs_train)
    adam = torch.optim.Adam(model.parameters(), lr=p_ADAM_LR)
    best_loss = math.inf
    best_iter = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []
    transition_accepted = False
    vcfgd_attempts = 0
    vcfgd_accepted = 0
    vcfgd_fallback_adam = 0
    refine_ref_data = math.nan
    refine_ref_mom = math.nan
    refine_ref_cont = math.nan
    refine_ref_tail = math.nan
    best_physics = math.inf
    f0, d0, m0, c0 = p_fixed_objective(model, data, X_fixed)
    history.append({'iteration': 0.0, 'stage': 'warm', 'optimizer': 'ridge', 'batch_total_loss': math.nan, 'fixed_loss': f0, 'fixed_data_loss': d0, 'fixed_momentum_loss': m0, 'fixed_continuity_loss': c0, 'pde_weight': 0.0, 'data_weight': p_DATA_WEIGHT_PREFIT, 'alpha': math.nan, 'eta': math.nan, 'grad_norm_before_clip': math.nan, 'vcfgd_accepted': math.nan, 'vcfgd_backtracks': math.nan})
    print(f"[warm start] data={warm['warm_data_loss']:.6e} | mom={warm['warm_momentum_loss']:.6e} | cont={warm['warm_continuity_loss']:.6e}")
    for k in range(1, iters + 1):
        lam = p_pde_weight(k)
        wd = p_data_weight(k)
        ib = p_stratified_observation_batch(data, rng_batch, p_OBS_BATCH)
        Xb = Xo_all[ib]
        ub = uo_all[ib]
        vb = vo_all[ib]
        if lam > 0.0 and p_REFRESH_EVERY > 0 and (k > p_PREFIT_END + 1) and ((k - (p_PREFIT_END + 1)) % p_REFRESH_EVERY == 0) and (not smoke_test):
            idx_f = p_sample_pde_flat_indices(p_N_F, data, rng_coll)
            X_f = p_tensor(p_flat_indices_to_coords(idx_f, data.X_star, data.t_star))
        model.train()
        model.zero_grad(set_to_none=True)
        ld_train = p_training_data_loss(model, Xb, ub, vb, data.u_scale, data.v_scale)
        if lam > 0.0:
            lm, lc = p_pde_losses(model, X_f)
        else:
            lm = torch.zeros((), dtype=p_DTYPE, device=p_DEVICE)
            lc = torch.zeros((), dtype=p_DTYPE, device=p_DEVICE)
        if k <= p_ADAM_END or smoke_test:
            phys = lam * (p_MOM_WEIGHT * lm + p_CONT_WEIGHT * lc)
            weighted_data = wd * ld_train
            loss = weighted_data + phys
        else:
            if not (math.isfinite(refine_ref_data) and math.isfinite(refine_ref_mom) and math.isfinite(refine_ref_cont)):
                raise RuntimeError('Physics-refinement reference values were not initialized at the Adam-vCFGD transition.')
            loss = p_REFINE_DATA_REL_WEIGHT * ld_train / max(refine_ref_data, 1e-14) + p_REFINE_MOM_REL_WEIGHT * lm / max(refine_ref_mom, 1e-14) + p_REFINE_CONT_REL_WEIGHT * lc / max(refine_ref_cont, 1e-14)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss at update {k}: {float(loss.detach())}')
        alpha = math.nan
        eta_used = p_ADAM_LR
        vcfgd_accept_flag = math.nan
        vcfgd_backtracks = math.nan
        if k <= p_ADAM_END or smoke_test:
            adam.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), p_CLIP_VALUE).detach().cpu())
            adam.step()
            opt_name = 'Adam'
        else:
            loss.backward()
            local_k0 = k - p_ADAM_END - 1
            vcfgd_attempts += 1
            accepted, alpha, grad_norm, eta_used, bt_used = p_safeguarded_refinement_vcfgd_step(model, local_k0, Xb, ub, vb, X_f, data, refine_ref_data, refine_ref_mom, refine_ref_cont)
            vcfgd_accept_flag = 1.0 if accepted else 0.0
            vcfgd_backtracks = float(bt_used)
            if accepted:
                vcfgd_accepted += 1
                opt_name = 'vCFGD'
            else:
                adam.zero_grad(set_to_none=True)
                ld_fb = p_training_data_loss(model, Xb, ub, vb, data.u_scale, data.v_scale)
                lm_fb, lc_fb = p_pde_losses(model, X_f)
                loss_fb = p_REFINE_DATA_REL_WEIGHT * ld_fb / max(refine_ref_data, 1e-14) + p_REFINE_MOM_REL_WEIGHT * lm_fb / max(refine_ref_mom, 1e-14) + p_REFINE_CONT_REL_WEIGHT * lc_fb / max(refine_ref_cont, 1e-14)
                loss_fb.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), p_CLIP_VALUE).detach().cpu())
                adam.step()
                vcfgd_fallback_adam += 1
                eta_used = p_ADAM_LR
                opt_name = 'Adam-fallback'
        if k == p_ADAM_END and (not smoke_test) and (p_ADAM_END < iters):
            idx_proj = p_sample_pde_flat_indices(p_PROJ_POINTS, data, rng_coll)
            X_proj = p_tensor(p_flat_indices_to_coords(idx_proj, data.X_star, data.t_star))
            accepted, d0p, p0p, t0p, d1p, p1p, t1p = p_try_controlled_physics_projection(model, data, X_proj, X_fixed)
            transition_accepted = accepted
            print(f'[controlled physics projection] accepted={accepted} | data {d0p:.6e}->{d1p:.6e} | tail {t0p:.6e}->{t1p:.6e} | physics {p0p:.6e}->{p1p:.6e}')
            _, refine_ref_data, refine_ref_mom, refine_ref_cont = p_fixed_objective(model, data, X_fixed)
            refine_ref_tail = p__training_tail_error(model, data)
            best_physics = refine_ref_mom + refine_ref_cont
            best_loss, _, _, _ = p_fixed_objective(model, data, X_fixed)
            best_iter = k
            best_state = copy.deepcopy(model.state_dict())
            print(f'[physics-refinement reference] data={refine_ref_data:.6e} | mom={refine_ref_mom:.6e} | cont={refine_ref_cont:.6e} | tail={refine_ref_tail:.6e}')
        do_check = smoke_test or k % p_CHECK_EVERY == 0 or k in (p_PREFIT_END, p_RAMP_END, p_ADAM_END, iters)
        if do_check:
            fval, fd, fm, fc = p_fixed_objective(model, data, X_fixed)
            if k <= p_PREFIT_END:
                stage = 'prefit'
            elif k < p_RAMP_END:
                stage = 'ramp'
            elif k <= p_ADAM_END:
                stage = 'adam-full'
            else:
                stage = 'physics-vcfgd'
            history.append({'iteration': float(k), 'stage': stage, 'optimizer': opt_name, 'batch_total_loss': float(loss.detach()), 'fixed_loss': fval, 'fixed_data_loss': fd, 'fixed_momentum_loss': fm, 'fixed_continuity_loss': fc, 'pde_weight': lam, 'data_weight': wd, 'alpha': alpha, 'eta': eta_used, 'grad_norm_before_clip': grad_norm, 'vcfgd_accepted': vcfgd_accept_flag, 'vcfgd_backtracks': vcfgd_backtracks})
            if k < p_ADAM_END:
                eligible = smoke_test or k >= p_RAMP_END
                if eligible and fval < best_loss:
                    best_loss = fval
                    best_iter = k
                    best_state = copy.deepcopy(model.state_dict())
            elif k >= p_ADAM_END and math.isfinite(refine_ref_data):
                ftail = p__training_tail_error(model, data)
                feasible = fd <= p_REFINE_DATA_CAP * refine_ref_data + 1e-15 and ftail <= p_REFINE_TAIL_CAP * refine_ref_tail + 1e-15
                physics_score = fm + fc
                if feasible and physics_score < best_physics:
                    best_physics = physics_score
                    best_loss = fval
                    best_iter = k
                    best_state = copy.deepcopy(model.state_dict())
            if smoke_test or k % p_PRINT_EVERY == 0 or k in (p_PREFIT_END, p_RAMP_END, p_ADAM_END, iters):
                alpha_txt = 'nan' if not math.isfinite(alpha) else f'{alpha:.9f}'
                print(f'[FINAL hybrid] k={k:5d} | {stage:9s} | opt={opt_name:8s} | lambda={lam:.3f} | wd={wd:.1f} | batch={float(loss.detach()):.6e} | fixed={fval:.6e} | data={fd:.6e} | mom={fm:.6e} | cont={fc:.6e} | alpha={alpha_txt} | eta={eta_used:.3e} | vcfgd_accept={vcfgd_accept_flag} | bt={vcfgd_backtracks} | ||g||preclip={grad_norm:.3e}')
    cpu_s = time.perf_counter() - tic
    terminal_state = copy.deepcopy(model.state_dict())
    terminal_fixed_loss = history[-1]['fixed_loss']
    if best_state is None:
        best_state = copy.deepcopy(terminal_state)
        best_iter = iters
        best_loss = terminal_fixed_loss
    return p_TrainResult(cpu_s=cpu_s, selected_iter=best_iter, selected_fixed_loss=float(best_loss), terminal_fixed_loss=float(terminal_fixed_loss), selected_state=best_state, terminal_state=terminal_state, history=history, transition_head_refresh_accepted=transition_accepted, vcfgd_attempts=vcfgd_attempts, vcfgd_accepted=vcfgd_accepted, vcfgd_fallback_adam=vcfgd_fallback_adam)

def p_predict_batched(model: p_SharedBiasWakeNet, X_np: np.ndarray, batch: int=8192) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, X_np.shape[0], batch):
            out.append(model(p_tensor(X_np[i:i + batch])).cpu().numpy())
    return np.vstack(out)

def p_heldout_velocity_metrics(model: p_SharedBiasWakeNet, data: p_WakeData) -> Dict[str, float]:
    idx = data.test_idx_eval
    X = p_flat_indices_to_coords(idx, data.X_star, data.t_star)
    u, v, _ = p_flat_indices_to_uvp(idx, data.U_star, data.P_star)
    pred = p_predict_batched(model, X)
    du = pred[:, 0:1] - u
    dv = pred[:, 1:2] - v
    vec_sq = du[:, 0] ** 2 + dv[:, 0] ** 2
    e_inf = float(np.sqrt(np.max(vec_sq)))
    e2 = float(np.sqrt(np.mean(vec_sq)))
    rel = p_safe_rel_l2(float(np.linalg.norm(np.column_stack([du[:, 0], dv[:, 0]]))), float(np.linalg.norm(np.column_stack([u[:, 0], v[:, 0]]))))
    return {'E_inf': e_inf, 'E2': e2, 'RelE2': rel, 'n_test': int(idx.size)}

def p_residual_metric(model: p_SharedBiasWakeNet, data: p_WakeData, n_eval: int) -> float:
    rng = np.random.RandomState(p_SEED + 999)
    idx = p_sample_pde_flat_indices(n_eval, data, rng)
    X = p_tensor(p_flat_indices_to_coords(idx, data.X_star, data.t_star))
    model.eval()
    with torch.no_grad():
        fu, fv, fc = p_pde_residual(model, X)
        val = torch.sqrt(torch.mean(fu ** 2 + fv ** 2 + fc ** 2))
    return float(val)

def p_evaluate_state(model: p_SharedBiasWakeNet, state: Dict[str, torch.Tensor], data: p_WakeData, n_res_eval: int) -> Dict[str, float]:
    model.load_state_dict(state)
    m = p_heldout_velocity_metrics(model, data)
    m['E_r'] = p_residual_metric(model, data, n_res_eval)
    return m

def p_save_history(path: Path, history: List[Dict[str, float]]) -> None:
    keys = ['iteration', 'stage', 'optimizer', 'batch_total_loss', 'fixed_loss', 'fixed_data_loss', 'fixed_momentum_loss', 'fixed_continuity_loss', 'pde_weight', 'data_weight', 'alpha', 'eta', 'grad_norm_before_clip', 'vcfgd_accepted', 'vcfgd_backtracks']
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in history:
            w.writerow({k: row.get(k, math.nan) for k in keys})


# Observation regimes

MASTER_N_OBS_CLEAN = 5000
MASTER_N_OBS_LIMITED = 1000
MASTER_NOISE_LEVEL = 0.01
MASTER_REGIMES = ("clean", "limited", "noise1")


def master_regime_label(regime: str) -> str:
    return {
        "clean": "Clean",
        "limited": "Limited",
        "noise1": "1% noise",
    }[regime]


def master_apply_regime(data, regime: str, is_proposed: bool):
    """
    Apply the manuscript observation protocol to a freshly loaded CLEAN data
    object without changing the common reference field, held-out test set, or
    PDE candidate set.

    Clean:
        all 5000 deterministic clean locations.

    Limited:
        first 1000 locations of that exact 5000-location clean design.

    1% noise:
        same 5000 clean locations with independent Gaussian perturbations
        scaled by the clean training-observation component standard deviations.

    This matches the previously audited hierarchy used in the manuscript code:
    seed 1234 for the 5000-location design and seed+77 for the noise draw.
    """
    if regime not in MASTER_REGIMES:
        raise ValueError(f"Unknown regime: {regime}")

    # Fresh loaders always create the deterministic 5000-location clean design.
    clean_idx = np.asarray(data.obs_idx, dtype=np.int64).copy()
    if clean_idx.size != MASTER_N_OBS_CLEAN:
        raise RuntimeError(
            f"Expected fresh clean design of {MASTER_N_OBS_CLEAN} observations; "
            f"got {clean_idx.size}."
        )

    if regime == "limited":
        obs_idx = clean_idx[:MASTER_N_OBS_LIMITED].copy()
    else:
        obs_idx = clean_idx.copy()

    # Use the implementation-specific coordinate/label accessors so the two
    # audited code paths remain independent but numerically identical.
    if is_proposed:
        X_obs = p_flat_indices_to_coords(obs_idx, data.X_star, data.t_star)
        u_clean, v_clean, _ = p_flat_indices_to_uvp(obs_idx, data.U_star, data.P_star)
        seed = p_SEED
    else:
        X_obs = b_flat_indices_to_coords(obs_idx, data.X_star, data.t_star)
        u_clean, v_clean, _ = b_flat_indices_to_uvp(obs_idx, data.U_star, data.P_star)
        seed = b_SEED

    u_train = np.asarray(u_clean, dtype=np.float64).copy()
    v_train = np.asarray(v_clean, dtype=np.float64).copy()

    if regime == "noise1":
        rng_noise = np.random.RandomState(seed + 77)
        su_noise = max(float(np.std(u_clean)), 1.0e-12)
        sv_noise = max(float(np.std(v_clean)), 1.0e-12)
        u_train += MASTER_NOISE_LEVEL * su_noise * rng_noise.randn(*u_clean.shape)
        v_train += MASTER_NOISE_LEVEL * sv_noise * rng_noise.randn(*v_clean.shape)

    data.obs_idx = obs_idx
    data.X_obs = X_obs
    data.u_obs_train = u_train
    data.v_obs_train = v_train
    data.u_mean = float(np.mean(u_train))
    data.v_mean = float(np.mean(v_train))
    data.u_scale = max(float(np.std(u_train)), 1.0e-12)
    data.v_scale = max(float(np.std(v_train)), 1.0e-12)
    data.p_scale = max(float(np.mean(u_train ** 2 + v_train ** 2)), 1.0e-12)
    return data


def master_regime_metadata(regime: str) -> Dict[str, object]:
    return {
        "regime": regime,
        "regime_label": master_regime_label(regime),
        "n_observations": (
            MASTER_N_OBS_LIMITED if regime == "limited" else MASTER_N_OBS_CLEAN
        ),
        "noise_level": MASTER_NOISE_LEVEL if regime == "noise1" else 0.0,
    }


# Common protocol checks and run orchestration

MASTER_METHOD_STANDARD = "Standard PINN + Adam"
MASTER_METHOD_R3 = "R3-PINN + Adam"
MASTER_METHOD_PROPOSED = "Proposed shared-bias PINN + Adam-vCFGD"


def master_sha12(a: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()[:12]


def master_assert_common_protocol(
    b_data, p_data, idx_f, idx_fixed, regime: str
) -> Dict[str, object]:
    expected_obs = (
        MASTER_N_OBS_LIMITED if regime == "limited" else MASTER_N_OBS_CLEAN
    )
    checks = {
        "q_is_0p7": b_Q_PHYS == p_Q_PHYS == 0.7,
        "nu_is_0p01": b_NU == p_NU == 0.01,
        "observation_count_matches_regime":
            b_data.obs_idx.size == p_data.obs_idx.size == expected_obs,
        "heldout_50000":
            b_data.test_idx_eval.size == p_data.test_idx_eval.size == 50_000,
        "active_pde_384": b_N_F == p_N_F == 384,
        "fixed_pde_1024": b_N_FIXED_F == p_N_FIXED_F == 1024,
        "residual_eval_4096": b_N_RES_EVAL == p_N_RES_EVAL == 4096,
        "updates_15000": b_ITERS == p_ITERS == 15_000,
        "obs_batch_1024": b_OBS_BATCH == p_OBS_BATCH == 1024,
        "clip_10": b_CLIP_VALUE == p_CLIP_VALUE == 10.0,
        "same_observation_indices":
            np.array_equal(b_data.obs_idx, p_data.obs_idx),
        "same_training_u":
            np.array_equal(b_data.u_obs_train, p_data.u_obs_train),
        "same_training_v":
            np.array_equal(b_data.v_obs_train, p_data.v_obs_train),
        "same_heldout_indices":
            np.array_equal(b_data.test_idx_eval, p_data.test_idx_eval),
        "same_transformed_time":
            np.array_equal(b_data.t_star, p_data.t_star),
        "same_spatial_grid":
            np.array_equal(b_data.X_star, p_data.X_star),
        "same_initial_pde_size": idx_f.size == 384,
        "same_fixed_pde_size": idx_fixed.size == 1024,
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(
            f"MASTER FAIRNESS AUDIT FAILED for {regime}: " + ", ".join(failed)
        )

    checks.update(master_regime_metadata(regime))
    checks.update({
        "obs_fingerprint": master_sha12(b_data.obs_idx),
        "training_u_fingerprint": master_sha12(b_data.u_obs_train),
        "training_v_fingerprint": master_sha12(b_data.v_obs_train),
        "heldout_fingerprint": master_sha12(b_data.test_idx_eval),
        "initial_pde_fingerprint": master_sha12(idx_f),
        "fixed_pde_fingerprint": master_sha12(idx_fixed),
    })

    # Hierarchy checks that matter for the final manuscript protocol.
    rng = np.random.RandomState(b_SEED)
    full_clean = rng.choice(
        b_data.n_total, MASTER_N_OBS_CLEAN, replace=False
    ).astype(np.int64)
    if regime == "limited":
        checks["limited_is_strict_clean_subset"] = np.array_equal(
            b_data.obs_idx, full_clean[:MASTER_N_OBS_LIMITED]
        )
    elif regime in ("clean", "noise1"):
        checks["uses_exact_clean_5000_locations"] = np.array_equal(
            b_data.obs_idx, full_clean
        )

    failed2 = [
        k for k, v in checks.items()
        if isinstance(v, (bool, np.bool_)) and not bool(v)
    ]
    if failed2:
        raise RuntimeError(
            f"MASTER REGIME AUDIT FAILED for {regime}: " + ", ".join(failed2)
        )
    return checks


def master_write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    keys = [
        "regime", "method", "params", "E_inf", "E2", "RelE2", "E_r",
        "selected_iter", "selected_training_objective", "cpu_training_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in keys})


def master_write_latex(path: Path, rows: List[Dict[str, object]]) -> None:
    """
    Write the compact manuscript-style nine-row table with Clean, Limited,
    and 1% noise regime blocks.
    """
    grouped = {r: [] for r in MASTER_REGIMES}
    for row in rows:
        grouped[str(row["regime"])].append(row)

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Cylinder-wake reconstruction results for \(q=0.7\). "
        r"All methods use 2544 trainable parameters.}",
        r"\label{tab:cylinder_wake_q07_combined}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{11.0pt}",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Regime & Method & \(E_{\infty}\) & \(E_2\) & "
        r"\(E_{2,\mathrm{rel}}\) & \(E_r\) & CPU (s) \\",
        r"\midrule",
    ]

    for j, regime in enumerate(MASTER_REGIMES):
        label = master_regime_label(regime)
        block = grouped[regime]
        for i, r in enumerate(block):
            regime_cell = label.replace("%", r"\%") if i == 0 else ""
            lines.append(
                f"{regime_cell} & {r['method']} & "
                f"\\({float(r['E_inf']):.4e}\\) & "
                f"\\({float(r['E2']):.4e}\\) & "
                f"\\({float(r['RelE2']):.4e}\\) & "
                f"\\({float(r['E_r']):.4e}\\) & "
                f"{float(r['cpu_training_s']):.2f} \\\\"
            )
        if j < len(MASTER_REGIMES) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def master_print_table(rows: List[Dict[str, object]]) -> None:
    print("\nFINAL MEASURED q=0.7 COMPARISON — CLEAN / LIMITED / 1% NOISE")
    print("=" * 133)
    print(
        f"{'Regime':10s} {'Method':45s} {'Params':>7s} "
        f"{'E_inf':>12s} {'E2':>12s} {'RelE2':>12s} "
        f"{'E_r':>12s} {'CPU(s)':>10s}"
    )
    print("-" * 133)
    for r in rows:
        print(
            f"{master_regime_label(str(r['regime'])):10s} "
            f"{str(r['method']):45s} {int(r['params']):7d} "
            f"{float(r['E_inf']):12.5e} {float(r['E2']):12.5e} "
            f"{float(r['RelE2']):12.5e} {float(r['E_r']):12.5e} "
            f"{float(r['cpu_training_s']):10.2f}"
        )
    print("=" * 133)
    print("Every row above was measured in this execution; no baseline metric is hard-coded.")


def master_run_baseline(
    method: str,
    model,
    data,
    idx_f: np.ndarray,
    idx_fixed: np.ndarray,
    iters: int,
    outdir: Path,
) -> Dict[str, object]:
    print("\n" + "=" * 96)
    print(f"TRAINING: {method}")
    print("=" * 96)
    t0 = time.perf_counter()
    tr = b_train_method(method, model, data, idx_f, idx_fixed, iters)
    cpu_master = time.perf_counter() - t0

    vm = b_heldout_velocity_metrics(model, data)
    er = b_residual_metric(model, data, n_eval=(256 if iters < b_ITERS else b_N_RES_EVAL))

    slug = "standard" if method == b_METHOD_STANDARD else "r3"
    b_save_history(outdir / f"{slug}_training_history.csv", tr.history)
    torch.save(tr.best_state, outdir / f"{slug}_selected_state.pt")

    return {
        "method": method,
        "params": tr.params,
        "E_inf": vm["E_inf"],
        "E2": vm["E2"],
        "RelE2": vm["RelE2"],
        "E_r": er,
        "selected_iter": tr.best_iter,
        "selected_training_objective": tr.best_fixed_loss,
        "cpu_training_s": cpu_master,
        "internal_cpu_s": tr.cpu_s,
    }


def master_run_proposed(
    data,
    idx_f: np.ndarray,
    idx_fixed: np.ndarray,
    iters: int,
    smoke_test: bool,
    outdir: Path,
    strict_scales: bool,
) -> Dict[str, object]:
    print("\n" + "=" * 96)
    print(f"TRAINING: {MASTER_METHOD_PROPOSED}")
    print("=" * 96)

    p_set_all_seeds(p_SEED)
    model = p_SharedBiasWakeNet(data).to(p_DEVICE)
    if p_count_params(model) != p_EXPECTED_PARAMS:
        raise RuntimeError(f"Proposed parameter count is {p_count_params(model)}, expected {p_EXPECTED_PARAMS}.")

    # Method-specific analytic/protocol checks before training.
    p_verify_time_map(data)
    p_verify_analytic_derivatives(model, data)
    p_audit_full_protocol(model, data, idx_f, idx_fixed, strict_scales=(strict_scales and not smoke_test))

    t0 = time.perf_counter()
    tr = p_train_full(
        model=model,
        data=data,
        idx_f_initial=idx_f,
        idx_fixed=idx_fixed,
        iters=iters,
        smoke_test=smoke_test,
    )
    cpu_master = time.perf_counter() - t0

    n_res = 256 if smoke_test else p_N_RES_EVAL
    selected = p_evaluate_state(model, tr.selected_state, data, n_res)
    terminal = p_evaluate_state(model, tr.terminal_state, data, n_res)

    p_save_history(outdir / "proposed_training_history.csv", tr.history)
    torch.save(tr.selected_state, outdir / "proposed_selected_state.pt")
    torch.save(tr.terminal_state, outdir / "proposed_terminal_state.pt")

    (outdir / "proposed_terminal_diagnostics.json").write_text(
        json.dumps({
            "selected": selected,
            "terminal": terminal,
            "selected_iter": tr.selected_iter,
            "selected_fixed_loss": tr.selected_fixed_loss,
            "terminal_fixed_loss": tr.terminal_fixed_loss,
            "transition_projection_accepted": tr.transition_head_refresh_accepted,
            "vcfgd_attempts": tr.vcfgd_attempts,
            "vcfgd_accepted": tr.vcfgd_accepted,
            "vcfgd_fallback_adam": tr.vcfgd_fallback_adam,
        }, indent=2),
        encoding="utf-8",
    )

    return {
        "method": MASTER_METHOD_PROPOSED,
        "params": p_count_params(model),
        "E_inf": selected["E_inf"],
        "E2": selected["E2"],
        "RelE2": selected["RelE2"],
        "E_r": selected["E_r"],
        "selected_iter": tr.selected_iter,
        "selected_training_objective": tr.selected_fixed_loss,
        "cpu_training_s": cpu_master,
        "internal_cpu_s": tr.cpu_s,
    }



# Manuscript figures

MASTER_FIG_CONVERGENCE = "Fig_Benchmark6_Q07_CylinderWake_Convergence.pdf"
MASTER_FIG_RECONSTRUCTION = "Fig_Benchmark6_Q07_CylinderWake_ReconstructionError.pdf"


def master_read_history(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read iteration and fixed_loss from one saved training-history CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Training history not found: {path}")
    iterations: List[float] = []
    fixed_loss: List[float] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "iteration" not in reader.fieldnames or "fixed_loss" not in reader.fieldnames:
            raise RuntimeError(
                f"History file {path} must contain 'iteration' and 'fixed_loss' columns."
            )
        for row in reader:
            iterations.append(float(row["iteration"]))
            fixed_loss.append(float(row["fixed_loss"]))
    if not iterations:
        raise RuntimeError(f"Training history is empty: {path}")
    return np.asarray(iterations, dtype=np.float64), np.asarray(fixed_loss, dtype=np.float64)


def master_make_convergence_figure(outdir: Path, figure_dir: Path) -> Path:
    """
    Generate the final three-method convergence figure from histories measured
    in the current master run. No metric or curve is hard-coded.
    """
    series = [
        ("Standard PINN + Adam", outdir / "standard_training_history.csv"),
        ("R3-PINN + Adam", outdir / "r3_training_history.csv"),
        ("Proposed shared-bias PINN + Adam-vCFGD", outdir / "proposed_training_history.csv"),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    for label, path in series:
        x, y = master_read_history(path)
        # Guard the logarithmic y-axis against an accidental numerical zero.
        y = np.maximum(y, 1.0e-16)
        ax.semilogy(x, y, linewidth=1.6, label=label)

    ax.axvline(1500, linestyle="--", linewidth=0.9)
    ax.axvline(3000, linestyle="--", linewidth=0.9)
    ax.axvline(12000, linestyle=":", linewidth=1.0)
    ax.set_xlabel("Update")
    ax.set_ylabel("Fixed full objective")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.22)
    fig.tight_layout()

    figure_dir.mkdir(parents=True, exist_ok=True)
    out = figure_dir / MASTER_FIG_CONVERGENCE
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def master_make_reconstruction_figure(
    data: p_WakeData,
    outdir: Path,
    figure_dir: Path,
    snapshot_index: int = 32,
) -> Path:
    """
    Generate the representative reconstruction/error figure from the selected
    proposed checkpoint saved by this master run. No retraining is performed.
    """
    if not (0 <= snapshot_index < data.n_time):
        raise ValueError(
            f"snapshot_index={snapshot_index} outside [0,{data.n_time - 1}]"
        )

    state_path = outdir / "proposed_selected_state.pt"
    if not state_path.exists():
        raise FileNotFoundError(
            f"Selected proposed checkpoint not found: {state_path}"
        )

    model = p_SharedBiasWakeNet(data).to(p_DEVICE)
    state = torch.load(state_path, map_location=p_DEVICE)
    model.load_state_dict(state)
    model.eval()

    tval = float(data.t_star[snapshot_index])
    X = np.column_stack(
        [
            data.X_star[:, 0],
            data.X_star[:, 1],
            np.full(data.n_space, tval, dtype=np.float64),
        ]
    )
    pred = p_predict_batched(model, X)

    u_ref = data.U_star[:, 0, snapshot_index]
    v_ref = data.U_star[:, 1, snapshot_index]
    u_pred = pred[:, 0]
    v_pred = pred[:, 1]

    mag_ref = np.sqrt(u_ref ** 2 + v_ref ** 2)
    mag_pred = np.sqrt(u_pred ** 2 + v_pred ** 2)
    vec_err = np.sqrt((u_pred - u_ref) ** 2 + (v_pred - v_ref) ** 2)

    x = data.X_star[:, 0]
    y = data.X_star[:, 1]
    tri = mtri.Triangulation(x, y)

    common_min = float(min(mag_ref.min(), mag_pred.min()))
    common_max = float(max(mag_ref.max(), mag_pred.max()))
    if not common_max > common_min:
        common_max = common_min + 1.0e-12
    common_levels = np.linspace(common_min, common_max, 70)

    err_max = max(float(vec_err.max()), 1.0e-12)
    err_levels = np.linspace(0.0, err_max, 70)

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.55), constrained_layout=True)

    c0 = axes[0].tricontourf(tri, mag_ref, levels=common_levels)
    axes[0].set_title("Reference velocity magnitude")
    fig.colorbar(c0, ax=axes[0], fraction=0.046, pad=0.04)

    c1 = axes[1].tricontourf(tri, mag_pred, levels=common_levels)
    axes[1].set_title("Predicted velocity magnitude")
    fig.colorbar(c1, ax=axes[1], fraction=0.046, pad=0.04)

    c2 = axes[2].tricontourf(tri, vec_err, levels=err_levels)
    axes[2].set_title("Velocity-vector error")
    fig.colorbar(c2, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_xlim(1.0, 8.0)
        ax.set_ylim(-2.0, 2.0)
        ax.set_aspect("equal", adjustable="box")

    fig.suptitle(
        f"Proposed method: selected checkpoint, snapshot {snapshot_index} "
        f"($t={tval:.3f}$)",
        fontsize=11,
    )

    figure_dir.mkdir(parents=True, exist_ok=True)
    out = figure_dir / MASTER_FIG_RECONSTRUCTION
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def master_generate_final_figures(
    p_data: p_WakeData,
    outdir: Path,
    figure_dir: Path,
    snapshot_index: int,
) -> Tuple[Path, Path]:
    """
    Generate both final manuscript figures. This is called only after a full
    three-method run, so all three histories and the proposed selected state
    come from the same audited execution.
    """
    conv = master_make_convergence_figure(outdir, figure_dir)
    recon = master_make_reconstruction_figure(
        p_data, outdir, figure_dir, snapshot_index=snapshot_index
    )
    return conv, recon


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "One-file q=0.7 cylinder-wake comparison for Clean, Limited, "
            "and 1% noise regimes: Standard, R3, Proposed."
        )
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to cylinder_nektar_wake.mat",
    )
    parser.add_argument(
        "--method",
        choices=("standard", "r3", "proposed", "all"),
        default="all",
        help="Run one method or the full three-method comparison.",
    )
    parser.add_argument(
        "--case",
        choices=("clean", "limited", "noise1", "all"),
        default="all",
        help=(
            "Observation regime. 'all' runs Clean, Limited, and 1%% noise "
            "and writes the final nine-row manuscript table."
        ),
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Short plumbing test only. NEVER report smoke-test metrics.",
    )
    parser.add_argument(
        "--figure-dir", type=str, default=None,
        help="Directory for clean-case manuscript PDFs. Default: ./Figs beside this script.",
    )
    parser.add_argument(
        "--snapshot-index", type=int, default=32,
        help="Source snapshot index for the clean reconstruction/error figure.",
    )
    parser.add_argument(
        "--no-figures", action="store_true",
        help="Skip clean-case manuscript figure generation.",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    if args.data:
        data_path = Path(args.data).expanduser().resolve()
    else:
        data_path = script_dir / "cylinder_nektar_wake.mat"
        if not data_path.exists() and not args.smoke_test:
            data_path = b_maybe_download(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    output_root = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else script_dir / "Benchmark6_CylinderWake_Q07_FINAL_ALL_REGIMES_RESULTS"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    figure_dir = (
        Path(args.figure_dir).expanduser().resolve()
        if args.figure_dir
        else script_dir / "Figs"
    )

    regimes = MASTER_REGIMES if args.case == "all" else (args.case,)
    methods = (
        ("standard", "r3", "proposed")
        if args.method == "all"
        else (args.method,)
    )
    baseline_iters = 10 if args.smoke_test else b_ITERS
    proposed_iters = 8 if args.smoke_test else p_ITERS

    all_rows: List[Dict[str, object]] = []
    all_audits: Dict[str, object] = {}

    for regime in regimes:
        # Reset all deterministic streams independently for every regime.
        b_set_all_seeds(b_SEED)
        p_set_all_seeds(p_SEED)

        case_outdir = output_root / regime
        case_outdir.mkdir(parents=True, exist_ok=True)

        # Load the exact common clean reference design, then apply the regime
        # hierarchy identically to both independently audited implementations.
        b_data = b_load_wake(data_path)
        p_data = p_load_wake(
            data_path,
            n_test_eval=(256 if args.smoke_test else p_N_TEST_EVAL),
        )
        p_data_audit = p_load_wake(data_path, n_test_eval=p_N_TEST_EVAL)

        b_data = master_apply_regime(b_data, regime, is_proposed=False)
        p_data = master_apply_regime(p_data, regime, is_proposed=True)
        p_data_audit = master_apply_regime(
            p_data_audit, regime, is_proposed=True
        )

        idx_f, idx_fixed = b_make_common_training_sets(
            b_data, b_N_F, b_N_FIXED_F, b_SEED
        )
        audit = master_assert_common_protocol(
            b_data, p_data_audit, idx_f, idx_fixed, regime
        )
        all_audits[regime] = audit

        print("\n" + "#" * 100)
        print(f"REGIME: {master_regime_label(regime)}")
        print("#" * 100)
        print("MASTER FAIRNESS AUDIT: PASSED")
        print("=" * 96)
        print(f"Dataset                    : {data_path}")
        print(f"q / nu                     : {b_Q_PHYS} / {b_NU}")
        print(f"Reference states           : {b_data.n_total}")
        print(f"Observations               : {b_data.obs_idx.size}")
        print(f"Observation noise          : {audit['noise_level'] * 100:.2f}%")
        print(f"Held-out states            : {b_data.test_idx_eval.size}")
        print(f"Active / fixed PDE points  : {b_N_F} / {b_N_FIXED_F}")
        print(f"Updates                    : {b_ITERS}")
        print(f"Observation fingerprint    : {audit['obs_fingerprint']}")
        print(f"Training-u fingerprint     : {audit['training_u_fingerprint']}")
        print(f"Training-v fingerprint     : {audit['training_v_fingerprint']}")
        print(f"Held-out fingerprint       : {audit['heldout_fingerprint']}")
        print(f"Initial PDE fingerprint    : {audit['initial_pde_fingerprint']}")
        print(f"Fixed PDE fingerprint      : {audit['fixed_pde_fingerprint']}")
        print("All three methods          : 2544 trainable parameters")
        if args.smoke_test:
            print("*** SMOKE TEST ONLY — DO NOT REPORT ITS METRICS ***")
        print("=" * 96)

        (case_outdir / "master_fairness_audit.json").write_text(
            json.dumps(audit, indent=2), encoding="utf-8"
        )
        np.savez_compressed(
            case_outdir / "common_split_and_collocation.npz",
            obs_idx=b_data.obs_idx,
            test_idx_eval=b_data.test_idx_eval,
            idx_f_initial=idx_f,
            idx_fixed=idx_fixed,
            source_tau_star=b_data.source_tau_star,
            transformed_t_star=b_data.t_star,
            u_obs_train=b_data.u_obs_train,
            v_obs_train=b_data.v_obs_train,
        )

        rows: List[Dict[str, object]] = []

        # Standard and R3 are constructed together to verify exact
        # initialization equality within the current regime.
        b_models = b_build_standard_r3_models(b_data)

        for name in methods:
            if name == "standard":
                row = master_run_baseline(
                    b_METHOD_STANDARD,
                    b_models[b_METHOD_STANDARD],
                    b_data,
                    idx_f,
                    idx_fixed,
                    baseline_iters,
                    case_outdir,
                )
            elif name == "r3":
                row = master_run_baseline(
                    b_METHOD_R3,
                    b_models[b_METHOD_R3],
                    b_data,
                    idx_f,
                    idx_fixed,
                    baseline_iters,
                    case_outdir,
                )
            elif name == "proposed":
                row = master_run_proposed(
                    p_data,
                    idx_f,
                    idx_fixed,
                    proposed_iters,
                    args.smoke_test,
                    case_outdir,
                    strict_scales=(regime == "clean"),
                )
            else:
                raise RuntimeError(name)

            row["regime"] = regime
            rows.append(row)
            all_rows.append(row)

        # Save each regime separately as well as later in the combined table.
        master_write_csv(
            case_outdir / f"final_{regime}_q07_comparison.csv", rows
        )
        (case_outdir / f"final_{regime}_q07_comparison.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )

        # Generate manuscript figures only from the final clean three-method
        # run. Limited/noise results are reported in the combined table.
        if (
            regime == "clean"
            and args.method == "all"
            and not args.smoke_test
            and not args.no_figures
        ):
            conv_path, recon_path = master_generate_final_figures(
                p_data=p_data,
                outdir=case_outdir,
                figure_dir=figure_dir,
                snapshot_index=args.snapshot_index,
            )
            print("\nFINAL CLEAN-CASE MANUSCRIPT FIGURES: PASSED")
            print(f"Convergence figure     : {conv_path}")
            print(f"Reconstruction figure  : {recon_path}")

    # -----------------------------------------------------------------
    # Combined outputs
    # -----------------------------------------------------------------
    combined_csv = output_root / "final_q07_all_regimes_comparison.csv"
    combined_tex = output_root / "final_q07_all_regimes_comparison.tex"
    combined_json = output_root / "final_q07_all_regimes_comparison.json"
    combined_audit = output_root / "final_q07_all_regimes_audit.json"

    master_write_csv(combined_csv, all_rows)
    master_write_latex(combined_tex, all_rows)
    combined_json.write_text(
        json.dumps(all_rows, indent=2), encoding="utf-8"
    )
    combined_audit.write_text(
        json.dumps(all_audits, indent=2), encoding="utf-8"
    )

    master_print_table(all_rows)
    print(f"\nCombined CSV   : {combined_csv}")
    print(f"Combined LaTeX : {combined_tex}")
    print(f"Combined JSON  : {combined_json}")
    print(f"Combined audit : {combined_audit}")
    print(f"All outputs    : {output_root}")



if __name__ == "__main__":
    main()
