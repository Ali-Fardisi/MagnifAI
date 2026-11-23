"""ODE samplers for dx/dt = b(x, t | y), t: 0 -> 1. The paper uses adaptive_sampler (SciPy RK45, atol 1e-6,
rtol 1e-3); euler_sampler is a fixed-step midpoint method."""
import torch
import numpy as np
from scipy.integrate import solve_ivp
from tqdm import tqdm


@torch.no_grad()
def euler_sampler(x_mod, y_mod, velocitynet, n_steps, final_only=False, verbose=False):
    images = []
    t = torch.linspace(0, 1, n_steps)
    with torch.no_grad():
        for i in range(n_steps - 1):
            t_start = torch.tensor([t[i]], dtype=torch.float32).to(x_mod.device)
            t_end = torch.tensor([t[i+1]], dtype=torch.float32).to(x_mod.device)
            t_mid = (t_start + t_end) / 2
            x_mid = x_mod + velocitynet(torch.cat((x_mod, y_mod.expand(x_mod.shape[0], -1, -1, -1)), dim=1), t_start.expand(x_mod.shape[0], -1).squeeze()) * ((t_end - t_start) / 2)
            x_mod = x_mod + (t_end - t_start) * velocitynet(torch.cat((x_mid, y_mod.expand(x_mod.shape[0], -1, -1, -1)), dim=1), t_mid.expand(x_mod.shape[0], -1).squeeze())
            
            image_norm = torch.norm(x_mod.view(x_mod.shape[0], -1), dim=-1).mean()
            
            if not final_only:
                images.append(x_mod.to('cpu'))
            
            if verbose:
                    print("step: {}, time: {}, image_norm: {}".format(i, t[i], image_norm.item()))
 
    if final_only:
        return [x_mod.to('cpu')]
    else:
        return images
        


@torch.no_grad()
def adaptive_sampler(x_mod, y_mod, velocitynet, n_steps, final_only=False, verbose=False):
    # adaptiv sampler using RK45 from scipy solve_ivp
    images = []
    t_evals = np.linspace(0, 1, n_steps)
    pbar = tqdm(n_steps, desc="Adaptive sampling", colour="blue")
    
    def odefunc(t, x):
        t_tensor = torch.tensor([t], dtype=torch.float32).to(x_mod.device)
        x_tensor = torch.tensor(x, dtype=torch.float32).view(x_mod.shape).to(x_mod.device)
        with torch.no_grad():
            v = velocitynet(torch.cat((x_tensor, y_mod.expand(x_mod.shape[0], -1, -1, -1)), dim=1), t_tensor.expand(x_mod.shape[0], -1).squeeze())
            
        pbar.update(1)
        pbar.set_description("Adaptive sampling t={:.4f}".format(t))
        return v.view(-1).detach().cpu().numpy()
    
    x0 = x_mod.view(-1).detach().cpu().numpy()
    abs_tol = 1e-6
    rel_tol = 1e-3
    
    sol = solve_ivp(odefunc, (0.0, 1.0), x0, method='RK45', dense_output=True, t_eval=t_evals, atol=abs_tol, rtol=rel_tol)
    pbar.close()
    if not sol.success:
        raise RuntimeError("ODE integration did not reach t = 1: {}".format(sol.message))
    
    for i, t in enumerate(sol.t):
        x_t = torch.tensor(sol.y[:, i], dtype=torch.float32).view(x_mod.shape)
        image_norm = torch.norm(x_t.view(x_t.shape[0], -1), dim=-1).mean()
        
        if not final_only:
            images.append(x_t.to('cpu'))
        
        if verbose:
            print("step: {}, time: {}, image_norm: {}".format(i, t, image_norm.item()))
            
    if final_only:
        return [torch.tensor(sol.y[:, -1], dtype=torch.float32).view(x_mod.shape)]
    else:
        return images
    