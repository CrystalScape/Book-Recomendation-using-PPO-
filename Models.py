import torch 
from torch.nn import Sequential , Module , ModuleList
from torch import nn 

class Positional_Embendding(Module): 
    def __init__(self,voc_size , hidden_size , drop_size):
        super().__init__()
        self.token_em = nn.Embedding(voc_size , hidden_size)
        self.pos_em = nn.Embedding(hidden_size , hidden_size)
        self.out = Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(drop_size))
    def forward(self , x:torch.Tensor):
        x = x.long()
        x_pos = torch.unsqueeze(torch.arange(torch.tensor(x.size(1)) , dtype=torch.long) , 0)
        pos = self.pos_em(x_pos)
        token = self.token_em(x)
        com = pos + token 
        x = self.out(com)
        return x 
    
class MultiheadAttention(Module): 
    class Attention(Module): 
        def __init__(self, hidden , head_dim):
            super().__init__()
            self.Q = nn.Linear(hidden , head_dim)
            self.K = nn.Linear(hidden , head_dim)
            self.V = nn.Linear(hidden , head_dim)
        def Scale_Dot_Product(self , q:torch.Tensor , k:torch.Tensor , v:torch.Tensor): 
            return torch.bmm(
                nn.functional.softmax(
                    torch.bmm(q , k.transpose(1,2)) / torch.sqrt(torch.tensor(k.size(-1))) , -1) , v)
        def forward(self, x): 
            return self.Scale_Dot_Product(self.Q(x) , self.K(x) , self.V(x))
    def __init__(self,hidden , head_size):
        super().__init__()
        self.L = nn.Linear(hidden , hidden)
        head_dims = hidden // head_size
        self.heads = ModuleList([MultiheadAttention.Attention(hidden , head_dims) for _ in range(head_size)])
    def forward(self , x): 
        x = torch.concat([h(x) for h in self.heads] , -1)
        x = self.L(x)
        return x 
    
class FeedForwradNet(Module): 
    def __init__(self,hidden , drop_outs):
        super().__init__()
        self.L1 = nn.Linear(hidden , hidden)
        self.Gel = nn.GELU()
        self.L2 = nn.Linear(hidden , hidden)
        self.Drops = nn.Dropout(drop_outs)
    def forward(self, x): 
        x = self.L1(x)
        x = self.Gel(x)
        x = self.L2(x)
        x = self.Drops(x)
        return x 
    
class Gaussian_Transformers_Encoders(Module): 
    def __init__(self, hidden , head_size , drops , voc , out , beta_softplus = 0.9):
        super().__init__()
        self.Posit = Positional_Embendding(voc , hidden , drops)
        self.RNNs = nn.RNN(hidden , hidden , 2, batch_first=True)
        self.Att = MultiheadAttention(hidden , head_size)
        self.FFN = FeedForwradNet(hidden , drops)
        self.Lnorms = nn.LayerNorm(hidden)
        self.tau = nn.Linear(hidden , out)
        self.var = nn.Linear(hidden , out)
        self.Actor = nn.Linear(hidden , out)
        self.Critic = nn.Linear(hidden , 1)
        self.bets = beta_softplus
    def Gaussian_LogProb(self , tau , vars , actor): 
        e1 = -(torch.square(actor - tau) / 2*vars)
        e2 = -(torch.log(torch.sqrt(2*torch.pi*vars)))
        return e1 + e2
    def forward(self , x): 
        x = self.Posit(x)
        h = torch.zeros((2 , x.size(0) , x.size(-1)))
        x , h = self.RNNs(x , h)
        x = x + self.Att(self.Lnorms(x))
        x = x + self.FFN(self.Lnorms(x))
        tau = nn.functional.tanh(self.tau(x))
        var = nn.functional.softplus(self.var(x) , beta=self.bets)
        act = self.Actor(self.Lnorms(x))
        Gaussian_actor = self.Gaussian_LogProb(tau , var , act)
        critic = self.Critic(self.Lnorms(x))
        return Gaussian_actor[: , 0 , :] , critic[: , 0 , :]
    
#dummys = torch.randint(0,120 , (1,100) , dtype=torch.long)
#models = Gaussian_Transformers_Encoders(768 , 12 , 0.5 , 500 , 400)
#act , crit = models(dummys)
#print(act[0].shape , crit[0][0])
