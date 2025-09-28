import os
import json
import wandb
import torch
import einops
import torch.nn as nn
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torch.nn.utils import clip_grad_norm_
from argparse import Namespace
from .memory import ReplayBuffer
from .models import (
    Encoder,
    Decoder,
    Dynamics,
    CostModel,
)
from torch.distributions import MultivariateNormal


def train_backbone(
    args: Namespace,
    train_buffer: ReplayBuffer,
    test_buffer: ReplayBuffer,
):

    # define models and optimizer
    device = "cuda" if (torch.cuda.is_available() and not args.disable_gpu) else "cpu"

    encoder = Encoder(
        y_dim=train_buffer.y_dim,
        a_dim=args.a_dim,
        hidden_dim=args.hidden_dim,
        dropout_p=args.dropout_p,
    ).to(device)

    decoder = Decoder(
        a_dim=args.a_dim,
        y_dim=train_buffer.y_dim,
        hidden_dim=args.hidden_dim,
        dropout_p=args.dropout_p,
    ).to(device)

    dynamics_model = Dynamics(
        x_dim=args.x_dim,
        u_dim=train_buffer.u_dim,
        a_dim=args.a_dim,
        min_var=args.min_var
    ).to(device)

    wandb.watch([encoder, dynamics_model, decoder], log="all", log_freq=10)

    all_params = (
        list(encoder.parameters()) +
        list(decoder.parameters()) + 
        list(dynamics_model.parameters())
    )

    optimizer = torch.optim.Adam(all_params, lr=args.lr, eps=args.eps)

    # train and test loop
    print("training ...")
    for update in tqdm(range((args.num_updates))):

        # train
        encoder.train()
        decoder.train()
        dynamics_model.train()

        y, u, _, _ = train_buffer.sample(
            batch_size=args.batch_size,
            chunk_length=args.chunk_length,
        )

        # convert to tensor, transform to device, reshape to time-first
        y = torch.as_tensor(y, device=device)
        y = einops.rearrange(y, "b l y -> l b y")
        u = torch.as_tensor(u, device=device)
        u = einops.rearrange(u, "b l u -> l b u")

        q_a_samples = encoder(einops.rearrange(y, "l b y -> (l b) y")).rsample()
        q_a_samples = einops.rearrange(
            q_a_samples,
            "(l b) a -> l b a",
            b=args.batch_size
        )

        # Initial distribution N(0, I)
        q_x = [MultivariateNormal(
            loc=torch.zeros((args.batch_size, args.x_dim), dtype=torch.float32, device=device),
            covariance_matrix=torch.diag_embed(torch.ones((args.batch_size, args.x_dim), device=device, dtype=torch.float32)),
        ) for _ in range(args.chunk_length)] 

        # Kalman filtering
        for t in range(1, args.chunk_length):
            q_x[t] = dynamics_model.posterior_step(
                dist=q_x[t-1],
                u=u[t-1],
                a=q_a_samples[t],
            )
        
        loss1 = 0.0
        loss2 = 0.0
        loss3 = 0.0

        for t in range(args.overshoot_d+1, args.chunk_length):
            # first loss term
            y_recon = decoder(q_a_samples[t])
            loss1 += nn.MSELoss()(y_recon, y[t])

            # second loss term
            # q(x_{t-d}|a_{1:t-d}, u_{0:t-d-1})
            past_q_x = q_x[t-args.overshoot_d]

            # q(x_t|a_{1:t}, u_{0:t-1})
            current_q_x = q_x[t]

            loss2 += dynamics_model.compute_kl_loss(
                past_q_x=past_q_x,
                current_q_x=current_q_x,
                u=u[t-args.overshoot_d: t],
            ).clamp(min=args.kl_free_nats).mean()

            # third loss term
            # q_a
            current_q_a = encoder(y[t])
            
            loss3 += dynamics_model.compute_logratio_loss(
                current_q_x=current_q_x,
                current_q_a=current_q_a,
                current_q_a_sample=q_a_samples[t],
            ).clamp(min=args.a_free_nats).mean()

        loss1 /= (args.chunk_length - args.overshoot_d - 1)
        loss2 /= (args.chunk_length - args.overshoot_d - 1)
        loss3 /= (args.chunk_length - args.overshoot_d - 1)

        loss = loss1 + args.kl_beta * loss2 + args.a_beta * loss3
        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(all_params, args.clip_grad_norm)
        optimizer.step()

        wandb.log({
            "train/loss1": loss1.item(),
            "train/loss2": loss2.item(),
            "train/loss3": loss3.item(),
            "train/total loss": loss.item(),
            "global_step": update+1,
        })

        # test
        if update % args.test_interval == 0:
            # test
            encoder.eval()
            decoder.eval()
            dynamics_model.eval()

            y, u, _, _ = test_buffer.sample(
                batch_size=args.batch_size,
                chunk_length=args.chunk_length,
            )

            with torch.no_grad():

                # convert to tensor, transform to device, reshape to time-first
                y = torch.as_tensor(y, device=device)
                y = einops.rearrange(y, "b l y -> l b y")
                u = torch.as_tensor(u, device=device)
                u = einops.rearrange(u, "b l u -> l b u")

                q_a_samples = encoder(einops.rearrange(y, "l b y -> (l b) y")).rsample()
                q_a_samples = einops.rearrange(
                    q_a_samples,
                    "(l b) a -> l b a",
                    b=args.batch_size
                )

                # Initial distribution N(0, I)
                q_x = [MultivariateNormal(
                    loc=torch.zeros((args.batch_size, args.x_dim), dtype=torch.float32, device=device),
                    covariance_matrix=torch.diag_embed(torch.ones((args.batch_size, args.x_dim), device=device, dtype=torch.float32)),
                ) for _ in range(args.chunk_length)]

                # Kalman filtering
                for t in range(1, args.chunk_length):
                    q_x[t] = dynamics_model.posterior_step(
                        dist=q_x[t-1],
                        u=u[t-1],
                        a=q_a_samples[t],
                    )
                
                loss1 = 0.0
                loss2 = 0.0
                loss3 = 0.0

                for t in range(args.overshoot_d+1, args.chunk_length):
                    # first loss term
                    y_recon = decoder(q_a_samples[t])
                    loss1 += nn.MSELoss()(y_recon, y[t])

                    # second loss term
                    # q(x_{t-d}|a_{1:t-d}, u_{0:t-d-1})
                    past_q_x = q_x[t-args.overshoot_d]

                    # q(x_t|a_{1:t}, u_{0:t-1})
                    current_q_x = q_x[t]

                    loss2 += dynamics_model.compute_kl_loss(
                        past_q_x=past_q_x,
                        current_q_x=current_q_x,
                        u=u[t-args.overshoot_d: t],
                    ).clamp(min=args.kl_free_nats).mean()

                    # third loss term
                    # q_a
                    current_q_a = encoder(y[t])
                    
                    loss3 += dynamics_model.compute_logratio_loss(
                        current_q_x=current_q_x,
                        current_q_a=current_q_a,
                        current_q_a_sample=q_a_samples[t],
                    ).clamp(min=args.a_free_nats).mean()

                loss1 /= (args.chunk_length - args.overshoot_d - 1)
                loss2 /= (args.chunk_length - args.overshoot_d - 1)
                loss3 /= (args.chunk_length - args.overshoot_d - 1)

                loss = loss1 + args.kl_beta * loss2 + args.a_beta * loss3

                wandb.log({
                    "test/loss1": loss1.item(),
                    "test/loss2": loss2.item(),
                    "test/loss3": loss3.item(),
                    "test/total loss": loss.item(),
                    "global_step": update+1,
                })
                

    save_dir = Path(args.log_dir) / args.run_id
    torch.save(encoder.state_dict(), save_dir / "encoder.pth")
    torch.save(decoder.state_dict(), save_dir / "decoder.pth")
    torch.save(dynamics_model.state_dict(), save_dir / "dynamics_model.pth")

    return encoder, decoder, dynamics_model


def train_cost(
    args: Namespace,
    encoder: Encoder,
    decoder: Decoder,
    dynamics_model: Dynamics,
    train_buffer: ReplayBuffer,
    test_buffer: ReplayBuffer,
):
    
    device = "cuda" if (torch.cuda.is_available() and not args.disable_gpu) else "cpu"
    
    cost_model = CostModel(
        x_dim=args.x_dim,
        u_dim=train_buffer.u_dim,
    ).to(device)

    # freeze backbone models
    for p in encoder.parameters():
        p.requires_grad = False

    for p in decoder.parameters():
        p.requires_grad = False

    for p in dynamics_model.parameters():
        p.requires_grad = False

    encoder.eval()
    decoder.eval()
    dynamics_model.eval()

    wandb.watch([cost_model], log="all", log_freq=10)

    all_params = list(cost_model.parameters())
    optimizer = torch.optim.Adam(all_params, lr=args.lr, eps=args.eps)

    # train and test loop
    print("training ...")
    for update in tqdm(range(args.num_updates)):

        # train
        cost_model.train()

        y, u, c, _ = train_buffer.sample(
            batch_size=args.batch_size,
            chunk_length=args.chunk_length,
        )

        # convert to tensor, transform to device, reshape to time-first
        y = torch.as_tensor(y, device=device)
        y = einops.rearrange(y, "b l y -> l b y")
        u = torch.as_tensor(u, device=device)
        u = einops.rearrange(u, "b l u -> l b u")
        c = torch.as_tensor(c, device=device)
        c = einops.rearrange(c, "b l 1 -> l b 1")

        q_a_samples = encoder(einops.rearrange(y, "l b y -> (l b) y")).rsample()
        q_a_samples = einops.rearrange(
            q_a_samples,
            "(l b) a -> l b a",
            b=args.batch_size
        )

        # Initial distribution N(0, I)
        q_x = [MultivariateNormal(
            loc=torch.zeros((args.batch_size, args.x_dim), dtype=torch.float32, device=device),
            covariance_matrix=torch.diag_embed(torch.ones((args.batch_size, args.x_dim), device=device, dtype=torch.float32)),
        ) for _ in range(args.chunk_length)] 

        # Kalman filtering
        for t in range(1, args.chunk_length):
            q_x[t] = dynamics_model.posterior_step(
                dist=q_x[t-1],
                u=u[t-1],
                a=q_a_samples[t],
            )

        cost_loss = 0.0

        for t in range(1, args.chunk_length):
            current_q_x_sample = q_x[t].rsample()
            cost_loss += nn.MSELoss()(cost_model(x=current_q_x_sample, u=u[t]), c[t])

        cost_loss /= (args.chunk_length - 1)

        optimizer.zero_grad()
        cost_loss.backward()
        clip_grad_norm_(all_params, args.clip_grad_norm)
        optimizer.step()

        wandb.log({
            "train/cost loss": cost_loss.item(),
            "global_step": update+1,
        })

        # test
        if update % args.test_interval == 0:
            cost_model.eval()

            y, u, c, _ = test_buffer.sample(
                batch_size=args.batch_size,
                chunk_length=args.chunk_length,
            )

            # convert to tensor, transform to device, reshape to time-first
            y = torch.as_tensor(y, device=device)
            y = einops.rearrange(y, "b l y -> l b y")
            u = torch.as_tensor(u, device=device)
            u = einops.rearrange(u, "b l u -> l b u")
            c = torch.as_tensor(c, device=device)
            c = einops.rearrange(c, "b l 1 -> l b 1")

            q_a_samples = encoder(einops.rearrange(y, "l b y -> (l b) y")).rsample()
            q_a_samples = einops.rearrange(
                q_a_samples,
                "(l b) a -> l b a",
                b=args.batch_size
            )

            # Initial distribution N(0, I)
            q_x = [MultivariateNormal(
                loc=torch.zeros((args.batch_size, args.x_dim), dtype=torch.float32, device=device),
                covariance_matrix=torch.diag_embed(torch.ones((args.batch_size, args.x_dim), device=device, dtype=torch.float32)),
            ) for _ in range(args.chunk_length)] 

            # Kalman filtering
            for t in range(1, args.chunk_length):
                q_x[t] = dynamics_model.posterior_step(
                    dist=q_x[t-1],
                    u=u[t-1],
                    a=q_a_samples[t],
                )
            
            cost_loss = 0.0

            for t in range(1, args.chunk_length):
                current_q_x_sample = q_x[t].rsample()
                cost_loss += nn.MSELoss()(cost_model(x=current_q_x_sample, u=u[t]), c[t])

            cost_loss /= (args.chunk_length - 1)

            wandb.log({
                "test/cost loss": cost_loss.item(),
                "global_step": update+1,

            })
            
    save_dir = Path(args.log_dir) / args.run_id
    torch.save(cost_model.state_dict(), save_dir / "cost_model.pth")

    return cost_model