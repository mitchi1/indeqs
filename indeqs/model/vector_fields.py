import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric


class FinalTanh_f(nn.Module):
    def __init__(
        self, input_channels, hidden_channels, hidden_hidden_channels, num_hidden_layers
    ):
        super(FinalTanh_f, self).__init__()

        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.hidden_hidden_channels = hidden_hidden_channels
        self.num_hidden_layers = num_hidden_layers

        self.linear_in = nn.Linear(hidden_channels, hidden_hidden_channels)

        self.linears = nn.ModuleList(
            torch.nn.Linear(hidden_hidden_channels, hidden_hidden_channels)
            for _ in range(num_hidden_layers - 1)
        )
        self.linear_out = nn.Linear(
            hidden_hidden_channels, input_channels * hidden_channels
        )  # 32,32*4  -> # 32,32,4

    def extra_repr(self):
        return (
            "input_channels: {}, hidden_channels: {}, hidden_hidden_channels: {}, num_hidden_layers: {}"
            "".format(
                self.input_channels,
                self.hidden_channels,
                self.hidden_hidden_channels,
                self.num_hidden_layers,
            )
        )

    def forward(self, z):

        z = self.linear_in(z)
        z = z.relu()

        for linear in self.linears:
            z = linear(z)
            z = z.relu()
        z = self.linear_out(z).view(
            *z.shape[:-1], self.hidden_channels, self.input_channels
        )
        z = z.tanh()
        return z


class ODE_control_horizon(nn.Module):
    def __init__(
        self,
        channels_in,
        chanels_hidden,
        num_hidden_layers,
        channels_out,
        activation_c: nn.Module,
    ):
        super(ODE_control_horizon, self).__init__()

        self.linear_in = nn.Linear(channels_in, chanels_hidden)
        self.linears = nn.ModuleList(
            torch.nn.Linear(chanels_hidden, chanels_hidden)
            for _ in range(num_hidden_layers - 1)
        )
        self.linear_out = nn.Linear(chanels_hidden, channels_out)
        self.activation_c = activation_c

    def forward(self, time, c):

        times_expanded = torch.ones_like(c) * time
        c_time = torch.cat([times_expanded, c], dim=-1)
        c = self.linear_in(c_time)
        c = self.activation_c(c)

        for linear in self.linears:
            c = linear(c)
            c = self.activation_c(c)

        c = self.linear_out(c)
        c = c.tanh()
        return c


class ODEFunc_p(nn.Module):
    def __init__(
        self,
        channels_in,
        p_hidden_channels,
        channels_out,
        p_num_hidden_layers,
        activation_p: nn.Module,
    ):
        super().__init__()

        # if self.times_as_input:
        channels_in = channels_in  # +1

        self.linear_in = nn.Linear(channels_in, p_hidden_channels)
        self.linears = nn.ModuleList(
            nn.Linear(p_hidden_channels, p_hidden_channels)
            for _ in range(p_num_hidden_layers - 1)
        )
        self.linear_out = nn.Linear(p_hidden_channels, channels_out)
        self.activation_p = nn.ReLU()

    def forward(self, times, p):

        p = self.linear_in(p)
        p = self.activation_p(p)

        for linear in self.linears:
            p = linear(p)
            p = self.activation_p(p)

        p = self.linear_out(p)
        p = p.tanh()
        return p


class VectorField_g(torch.nn.Module):
    def __init__(
        self,
        input_channels,
        hidden_channels,
        hidden_hidden_channels,
        num_hidden_layers,
        num_nodes,
        cheb_k,
        embed_dim,
        g_type,
        graph_adj,
        adj_power,
        lower_adj_power_index,
        args,
    ):
        super(VectorField_g, self).__init__()

        self.args = args
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.hidden_hidden_channels = hidden_hidden_channels
        self.num_hidden_layers = num_hidden_layers
        self.linear_in = torch.nn.Linear(hidden_channels, hidden_hidden_channels)

        self.linear_out = torch.nn.Linear(
            hidden_hidden_channels, hidden_channels * hidden_channels
        )  # 32,32*4  -> # 32,32,4

        self.g_type = g_type
        if self.g_type == "agc":
            self.node_embeddings = nn.Parameter(
                torch.randn(num_nodes, embed_dim), requires_grad=True
            )
            self.cheb_k = cheb_k
            self.weights_pool = nn.Parameter(
                torch.FloatTensor(
                    embed_dim, cheb_k, hidden_hidden_channels, hidden_hidden_channels
                )
            )
            self.bias_pool = nn.Parameter(
                torch.FloatTensor(embed_dim, hidden_hidden_channels)
            )

        # fully connected graph setting, where the adjaceny is learnt via the
        # parameters
        elif self.g_type == "fcg":
            self.adjacency = (
                nn.Parameter(torch.FloatTensor(num_nodes, num_nodes))
                .to(torch.float)
                .to(self.args.rank)
            )

        # undirected real topology graph, real topology graph or weighted rtg
        elif self.g_type in ["urtg", "rtg", "wrtg"]:
            if self.args.learnable_K == 0:
                self.adjacency = torch.sum(
                    torch.stack(
                        [
                            torch.linalg.matrix_power(graph_adj, power).to(torch.float)
                            for power in range(lower_adj_power_index, adj_power + 1)
                        ],
                        dim=0,
                    ),
                    axis=0,
                ).to(self.args.rank)

            else:
                self.adj_coeffs = nn.Parameter(
                    torch.zeros([self.args.learnable_K + 1], device=self.args.rank),
                    requires_grad=True,
                )
                self.pwr_matrices = torch.stack(
                    [
                        torch.linalg.matrix_power(graph_adj, power).to(torch.float)
                        for power in range(0, self.args.learnable_K + 1)
                    ],
                    dim=0,
                ).to(self.args.rank)

        # identity
        elif self.g_type == "id":
            self.adjacency = torch.eye(num_nodes).to(self.args.rank)

        # GNN
        elif self.g_type == "gnn":
            self.edge_index = (
                graph_adj.nonzero().t().contiguous().to(torch.int64).to(args.rank)
            )

            class MyGNNLayer(torch_geometric.nn.conv.MessagePassing):
                def __init__(self):
                    super().__init__(aggr="sum")

                def forward(self, x, edge_index):
                    return self.propagate(edge_index=edge_index, x=x)

                def message(self, x_j):
                    return x_j  # must define this in most real-world cases

            self.gnn = MyGNNLayer().to(args.rank)

        elif self.g_type == "lgc":
            self.adjacency = graph_adj.to(self.args.rank).to(torch.float)
            self.edge_index = (
                graph_adj.nonzero().t().contiguous().to(torch.int64).to(args.rank)
            )
            self.cheb_k = cheb_k
            self.weights_pool = nn.Parameter(
                torch.FloatTensor(
                    embed_dim, cheb_k, hidden_hidden_channels, hidden_hidden_channels
                )
            )
            self.bias_pool = nn.Parameter(
                torch.FloatTensor(embed_dim, hidden_hidden_channels)
            )
            self.node_embeddings = nn.Parameter(
                torch.randn(num_nodes, embed_dim), requires_grad=True
            )

    def extra_repr(self):
        return (
            "input_channels: {}, hidden_channels: {}, hidden_hidden_channels: {}, num_hidden_layers: {}"
            "".format(
                self.input_channels,
                self.hidden_channels,
                self.hidden_hidden_channels,
                self.num_hidden_layers,
            )
        )

    def forward(self, z):
        z = self.linear_in(z)
        z = z.relu()

        if self.g_type == "agc":
            z = self.agc(z)

        elif self.g_type == "lgc":
            z = self.lgc(z)

        elif self.g_type == "fcg":
            z = self.adj_multi(z)

        elif self.g_type == "urtg":
            z = self.adj_multi(z)

        elif self.g_type == "rtg":
            if self.args.learnable_K == 0:
                z = self.adj_multi(z)
            else:
                sigm_adj_coeffs = torch.sigmoid(self.adj_coeffs)
                weighted_adj_matrices = (
                    sigm_adj_coeffs.unsqueeze(-1).unsqueeze(-1) * self.pwr_matrices
                )
                weighted_adj_matrices_sum = weighted_adj_matrices.sum(dim=0)
                z = torch.einsum("nm,bno->bmo", weighted_adj_matrices_sum, z)

        elif self.g_type == "wrtg":
            z = self.adj_multi(z)
        elif self.g_type == "id":
            z = self.adj_multi(z)

        elif self.g_type == "gnn":
            z = self.gnn.forward(z, self.edge_index)

        else:
            raise ValueError("Check g_type argument")

        # FIXME:
        z = self.linear_out(z).view(
            *z.shape[:-1], self.hidden_channels, self.hidden_channels
        )
        z = z.tanh()
        return z  # torch.Size([64, 307, 64, 1])

    def agc(self, z):
        """
        Adaptive Graph Convolution
        - Node Adaptive Parameter Learning
        - Data Adaptive Graph Generation
        """
        node_num = self.node_embeddings.shape[0]
        supports = F.softmax(
            F.relu(
                torch.mm(self.node_embeddings, self.node_embeddings.transpose(0, 1))
            ),
            dim=1,
        )
        # laplacian=False
        laplacian = False
        if laplacian == True:
            support_set = [supports, -torch.eye(node_num).to(supports.device)]
        else:
            support_set = [torch.eye(node_num).to(supports.device), supports]
        for k in range(2, self.cheb_k):
            support_set.append(
                torch.matmul(2 * supports, support_set[-1]) - support_set[-2]
            )
        supports = torch.stack(support_set, dim=0)
        weights = torch.einsum(
            "nd,dkio->nkio", self.node_embeddings, self.weights_pool
        )  # N, cheb_k, dim_in, dim_out
        bias = torch.matmul(self.node_embeddings, self.bias_pool)  # N, dim_out
        x_g = torch.einsum("knm,bmc->bknc", supports, z)  # B, cheb_k, N, dim_in
        x_g = x_g.permute(0, 2, 1, 3)  # B, N, cheb_k, dim_in
        z = torch.einsum("bnki,nkio->bno", x_g, weights) + bias  # b, N, dim_out
        return z

    def lgc(self, z):
        """
        laplacian Graph Convolution
        """
        col, row = self.edge_index
        deg = torch_geometric.utils.degree(col, self.args.num_nodes)
        inv_deg = torch.where(deg != 0, 1.0 / deg, torch.zeros_like(deg))
        D_inv = torch.diag_embed(inv_deg)
        P_out = D_inv @ self.adjacency
        P_out_scaled = 2 * P_out - torch.eye(self.args.num_nodes).to(self.args.rank)
        support_set = [torch.eye(self.args.num_nodes).to(P_out.device), P_out_scaled]
        # default cheb_k = 3
        for k in range(2, self.cheb_k):
            support_set.append(
                torch.matmul(2 * P_out_scaled, support_set[-1]) - support_set[-2]
            )
        supports = torch.stack(support_set, dim=0)
        weights = torch.einsum(
            "nd,dkio->nkio", self.node_embeddings, self.weights_pool
        )  # N, cheb_k, dim_in, dim_out
        bias = torch.matmul(self.node_embeddings, self.bias_pool)  # N, dim_out
        x_g = torch.einsum("knm,bmc->bknc", supports, z)  # B, cheb_k, N, dim_in
        x_g = x_g.permute(0, 2, 1, 3)  # B, N, cheb_k, dim_in
        z = torch.einsum("bnki,nkio->bno", x_g, weights) + bias  # b, N, dim_out
        return z

    def adj_multi(self, z):
        Az = torch.einsum("nm,bno->bmo", self.adjacency, z)
        return Az
