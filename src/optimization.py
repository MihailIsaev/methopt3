from collections import defaultdict
import numpy as np
from numpy.linalg import norm, solve
from time import time


def subgradient_method(oracle, x_0, tolerance=1e-5, max_iter=1000, alpha_0=1.0,
                       display=False, trace=False):
    history = defaultdict(list) if trace else None
    x_k = np.copy(x_0)
    best_x = np.copy(x_0)
    best_f = oracle.func(x_k)
    
    start_time = time()
    for k in range(max_iter):
        f_k = oracle.func(x_k)
        if f_k < best_f:
            best_f = f_k
            best_x = np.copy(x_k)
            
        if trace:
            history['func'].append(f_k)
            history['time'].append(time() - start_time)
            history['x'].append(np.copy(x_k))
                
        g_k = oracle.subgrad(x_k)
        
        alpha_k = alpha_0 / np.sqrt(k + 1)
        x_next = x_k - alpha_k * g_k
        
        if norm(x_next - x_k) / max(1, norm(x_k)) <= tolerance:
            if trace:
                history['func'].append(oracle.func(x_next))
                history['time'].append(time() - start_time)
                history['x'].append(np.copy(x_next))
            if oracle.func(x_next) < best_f:
                best_x = np.copy(x_next)
            return best_x, 'success', history
            
        x_k = x_next
        
    return best_x, 'iterations_exceeded', history


def proximal_gradient_method(oracle, x_0, L_0=1.0, tolerance=1e-5,
                             max_iter=1000, trace=False, display=False):
    history = defaultdict(list) if trace else None
    x_k = np.copy(x_0)
    L_k = L_0
    
    start_time = time()
    for k in range(max_iter):
        f_k = oracle.func(x_k)
        if trace:
            history['func'].append(f_k)
            history['time'].append(time() - start_time)
            history['x'].append(np.copy(x_k))
                
        while True:
            alpha = 1.0 / L_k
            grad = oracle.grad(x_k)
            x_next = oracle.prox(x_k - alpha * grad, alpha)
            
            f_next_smooth = oracle._f.func(x_next)
            f_k_smooth = oracle._f.func(x_k)
            diff = x_next - x_k
            
            if f_next_smooth <= f_k_smooth + np.dot(grad, diff) + (L_k / 2.0) * np.sum(diff**2) + 1e-12:
                break
            L_k *= 2.0
            
        if norm(x_next - x_k) / max(1, norm(x_k)) <= tolerance:
            if trace:
                history['func'].append(oracle.func(x_next))
                history['time'].append(time() - start_time)
                history['x'].append(np.copy(x_next))
            return x_next, 'success', history
            
        x_k = x_next
        L_k = max(L_0, L_k / 2.0)
        
    return x_k, 'iterations_exceeded', history


def proximal_fast_gradient_method(oracle, x_0, L_0=1.0, tolerance=1e-5,
                                  max_iter=1000, trace=False, display=False):
    history = defaultdict(list) if trace else None
    x_k = np.copy(x_0)
    v_k = np.copy(x_0)
    A_k = 0.0
    L_k = L_0
    
    best_x = np.copy(x_k)
    best_f = oracle.func(x_k)
    
    start_time = time()
    for k in range(max_iter):
        f_k = oracle.func(x_k)
        if f_k < best_f:
            best_f = f_k
            best_x = np.copy(x_k)
            
        if trace:
            history['func'].append(f_k)
            history['time'].append(time() - start_time)
            history['x'].append(np.copy(x_k))
                
        while True:
            a_k = (1.0 + np.sqrt(1.0 + 4.0 * L_k * A_k)) / (2.0 * L_k)
            A_next = A_k + a_k
            y_k = (A_k * x_k + a_k * v_k) / A_next
            
            grad = oracle.grad(y_k)
            alpha = 1.0 / L_k
            x_next = oracle.prox(y_k - alpha * grad, alpha)
            
            f_next_smooth = oracle._f.func(x_next)
            f_y_smooth = oracle._f.func(y_k)
            diff = x_next - y_k
            
            if f_next_smooth <= f_y_smooth + np.dot(grad, diff) + (L_k / 2.0) * np.sum(diff**2) + 1e-12:
                v_next = v_k + (A_next / a_k) * (x_next - y_k)
                break
            L_k *= 2.0
            
        if norm(x_next - x_k) / max(1, norm(x_k)) <= tolerance:
            if oracle.func(x_next) < best_f:
                best_x = np.copy(x_next)
            if trace:
                history['func'].append(oracle.func(x_next))
                history['time'].append(time() - start_time)
                history['x'].append(np.copy(x_next))
            return best_x, 'success', history
            
        x_k = x_next
        v_k = v_next
        A_k = A_next
        L_k = max(L_0, L_k / 2.0)
        
    return best_x, 'iterations_exceeded', history


def frank_wolfe_method(oracle, x_0, R, tolerance=1e-5, max_iter=1000,
                       step_size_strategy='standard', trace=False, display=False):
    history = defaultdict(list) if trace else None
    x_k = np.copy(x_0)
    
    start_time = time()
    for k in range(max_iter):
        f_k = oracle.func(x_k)
        if trace:
            history['func'].append(f_k)
            history['time'].append(time() - start_time)
            history['x'].append(np.copy(x_k))
                
        grad = oracle.grad(x_k)
        
        idx = np.argmax(np.abs(grad))
        y_k = np.zeros_like(grad)
        y_k[idx] = -R * np.sign(grad[idx])
        
        fw_gap = np.dot(grad, x_k - y_k)
        if trace:
            history['fw_gap'].append(fw_gap)
            
        if fw_gap <= tolerance:
            if trace:
                history['func'].append(oracle.func(x_k))
                history['time'].append(time() - start_time)
            return x_k, 'success', history
            
        if step_size_strategy == 'standard':
            gamma = 2.0 / (k + 2.0)
        elif step_size_strategy == 'armijo':
            gamma = 1.0
            c = 1e-4
            rho = 0.5
            diff = y_k - x_k
            grad_diff = np.dot(grad, diff)
            while oracle.func(x_k + gamma * diff) > f_k + c * gamma * grad_diff:
                gamma *= rho
        else:
            raise ValueError("Unknown step_size_strategy")
            
        x_k = x_k + gamma * (y_k - x_k)
        
    return x_k, 'iterations_exceeded', history


def barrier_method(oracle, x_0, u_0, lambda_reg, t_0=1.0, mu=10.0,
                   tolerance_inner=1e-6, tolerance_outer=1e-5,
                   max_iter=100, max_inner_iter=100,
                   trace=False, display=False):
    from oracles import BarrierL1Oracle
    history = defaultdict(list) if trace else None
    
    n = len(x_0)
    z_k = np.concatenate([x_0, u_0])
    t_k = t_0
    
    start_time = time()
    for k in range(max_iter):
        barrier_oracle = BarrierL1Oracle(oracle, lambda_reg, t_k)
        
        z = np.copy(z_k)
        g_0 = barrier_oracle.grad(z)
        stop_crit = tolerance_inner * np.sum(g_0**2)
        
        for i_iter in range(max_inner_iter):
            f_z = barrier_oracle.func(z)
            g_z = barrier_oracle.grad(z)
            
            if np.sum(g_z**2) <= stop_crit and i_iter > 0:
                break
                
            H_z = barrier_oracle.hess(z)
            
            try:
                d = solve(H_z, -g_z)
            except np.linalg.LinAlgError:
                d = -g_z
                
            dx, du = barrier_oracle._split(d)
            x, u = barrier_oracle._split(z)
            
            alpha_max = np.inf
            for i in range(n):
                if du[i] - dx[i] < 0:
                    alpha_max = min(alpha_max, -(u[i] - x[i]) / (du[i] - dx[i]))
                if du[i] + dx[i] < 0:
                    alpha_max = min(alpha_max, -(u[i] + x[i]) / (du[i] + dx[i]))
                    
            alpha = min(1.0, 0.99 * alpha_max)
            
            c = 1e-4
            rho = 0.5
            grad_d = np.dot(g_z, d)
            while True:
                z_new = z + alpha * d
                x_new, u_new = barrier_oracle._split(z_new)
                if np.all(u_new - x_new > 1e-12) and np.all(u_new + x_new > 1e-12):
                    if barrier_oracle.func(z_new) <= f_z + c * alpha * grad_d:
                        break
                alpha *= rho
                if alpha < 1e-15:
                    break
                
            z = z + alpha * d
            
        z_k = z
        x_k, u_k = barrier_oracle._split(z_k)
        
        if trace:
            history['func'].append(oracle.func(x_k) + lambda_reg * np.linalg.norm(x_k, 1))
            history['time'].append(time() - start_time)
            
        gap = 2.0 * n / t_k
        if gap <= tolerance_outer:
            return x_k, u_k, 'success', history
            
        t_k *= mu
        
    x_k, u_k = barrier_oracle._split(z_k)
    return x_k, u_k, 'iterations_exceeded', history


def nesterov_accelerated_gradient(oracle, x_0, L_0=1.0, tolerance=1e-5,
                                  max_iter=1000, trace=False, display=False):
    """
    Nesterov Accelerated Gradient for smooth functions, 
    with adaptive line search for unknown L_f.
    Useful for Track 7 (Smoothed L1 + Exponential Loss).
    """
    history = defaultdict(list) if trace else None
    x_k = np.copy(x_0)
    v_k = np.copy(x_0)
    A_k = 0.0
    L_k = L_0
    
    best_x = np.copy(x_k)
    best_f = oracle.func(x_k)
    
    start_time = time()
    for k in range(max_iter):
        f_k = oracle.func(x_k)
        if f_k < best_f:
            best_f = f_k
            best_x = np.copy(x_k)
            
        if trace:
            history['func'].append(f_k)
            history['time'].append(time() - start_time)
            history['x'].append(np.copy(x_k))
                
        while True:
            a_k = (1.0 + np.sqrt(1.0 + 4.0 * L_k * A_k)) / (2.0 * L_k)
            A_next = A_k + a_k
            y_k = (A_k * x_k + a_k * v_k) / A_next
            
            grad = oracle.grad(y_k)
            alpha = 1.0 / L_k
            x_next = y_k - alpha * grad
            
            f_next = oracle.func(x_next)
            f_y = oracle.func(y_k)
            diff = x_next - y_k
            
            if f_next <= f_y + np.dot(grad, diff) + (L_k / 2.0) * np.sum(diff**2) + 1e-12:
                v_next = v_k + (A_next / a_k) * (x_next - y_k)
                break
            L_k *= 2.0
            
        if norm(x_next - x_k) / max(1, norm(x_k)) <= tolerance:
            if oracle.func(x_next) < best_f:
                best_x = np.copy(x_next)
            if trace:
                history['func'].append(oracle.func(x_next))
                history['time'].append(time() - start_time)
            return best_x, 'success', history
            
        x_k = x_next
        v_k = v_next
        A_k = A_next
        L_k = max(L_0, L_k / 2.0)
        
    return best_x, 'iterations_exceeded', history