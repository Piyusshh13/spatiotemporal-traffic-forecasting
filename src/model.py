import torch
import torch.nn as nn
import random
import numpy as np

class DiffusionConv(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        supports,
        diffusion_steps=2
    ):
        super().__init__()

        self.diffusion_steps = diffusion_steps

        # Store graph matrices and their powers
        support_list = []

        for support in supports:
            support = support.float()

            current = support

            for k in range(1, diffusion_steps + 1):
                support_list.append(current)
                current = current @ support

        for i, support in enumerate(support_list):
            self.register_buffer(
                f"support_{i}",
                support
            )

        self.num_supports = len(support_list)

        # Original features + propagated features
        total_input_dim = (
            input_dim * (1 + self.num_supports)
        )

        self.linear = nn.Linear(
            total_input_dim,
            output_dim
        )

    def forward(self, x):
        # x: (batch, sensors, features)

        features = [x]

        for i in range(self.num_supports):
            support = getattr(self, f"support_{i}")

            propagated = torch.einsum(
                "ij,bjf->bif",
                support,
                x
            )

            features.append(propagated)

        x = torch.cat(features, dim=-1)

        return self.linear(x)


class DiffusionGRUCell(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        supports,
        diffusion_steps=2
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Reset and update gates
        self.gate_conv = DiffusionConv(
            input_dim + hidden_dim,
            2 * hidden_dim,
            supports,
            diffusion_steps
        )

        # Candidate hidden state
        self.candidate_conv = DiffusionConv(
            input_dim + hidden_dim,
            hidden_dim,
            supports,
            diffusion_steps
        )

    def forward(self, x, h):
        # x: (batch, sensors, input_dim)
        # h: (batch, sensors, hidden_dim)

        combined = torch.cat([x, h], dim=-1)

        gates = torch.sigmoid(
            self.gate_conv(combined)
        )

        reset_gate, update_gate = torch.chunk(
            gates,
            2,
            dim=-1
        )

        candidate_input = torch.cat(
            [x, reset_gate * h],
            dim=-1
        )

        candidate = torch.tanh(
            self.candidate_conv(candidate_input)
        )

        h_new = (
            update_gate * h
            + (1 - update_gate) * candidate
        )

        return h_new


class DCRNN(nn.Module):
  def __init__(
    self,
    P_forward,
    P_backward,
    input_mean,
    input_std,
    target_mean,
    target_std,
    hidden_dim=64,
    output_steps=12
):
        super().__init__()

        supports = [P_forward, P_backward]

        self.hidden_dim = hidden_dim
        self.output_steps = output_steps

        self.register_buffer(
           "target_mean",
           torch.tensor(float(target_mean), dtype=torch.float32)
        )

        self.register_buffer(
           "target_std",
             torch.tensor(float(target_std), dtype=torch.float32)
        )

        # Input normalization
        self.register_buffer(
            "input_mean",
            torch.tensor(
                np.asarray(input_mean).reshape(-1),
                dtype=torch.float32
            )
        )

        self.register_buffer(
            "input_std",
            torch.tensor(
                np.asarray(input_std).reshape(-1),
                dtype=torch.float32
            )
        )

        # Encoder receives speed + time-of-day
        self.encoder = DiffusionGRUCell(
            input_dim=2,
            hidden_dim=hidden_dim,
            supports=supports
        )

        # Decoder receives previous predicted speed
        self.decoder = DiffusionGRUCell(
            input_dim=1,
            hidden_dim=hidden_dim,
            supports=supports
        )

        self.output_layer = nn.Linear(
            hidden_dim,
            1
        )


  def forward(
        self,
        x,
        targets=None,
        teacher_forcing_ratio=0.5
    ):

    batch_size, num_sensors, history_steps, _ = x.shape


   # Save last observed raw traffic speed FIRST
    last_speed = x[:, :, -1, 0:1]

   # Normalize historical features
    x = (
       x - self.input_mean.view(1, 1, 1, 2)
   ) / self.input_std.view(1, 1, 1, 2)

    # -------- ENCODER --------
    h = torch.zeros(
        batch_size,
        num_sensors,
        self.hidden_dim,
        device=x.device
    )

    for t in range(history_steps):
        x_t = x[:, :, t, :]
        h = self.encoder(x_t, h)

    # Normalize initial decoder speed using target statistics
    decoder_input = (
    last_speed - self.target_mean
  ) / self.target_std

    predictions = []

    # -------- DECODER --------
    for t in range(self.output_steps):

        h = self.decoder(decoder_input, h)

        pred = self.output_layer(h)
        predictions.append(pred)

        decoder_input = pred

        if targets is not None and t < self.output_steps - 1:
            if random.random() < teacher_forcing_ratio:
                decoder_input = (
                    targets[:, :, t:t+1]
                    - self.target_mean
                 ) / self.target_std

    predictions = torch.cat(predictions, dim=-1)

    return predictions
