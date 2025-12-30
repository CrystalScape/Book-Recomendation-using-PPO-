import torch 
import numpy as np

class PPOs: 
    def __init__(self , gamma:float , coef:float , coef_v:float , 
                tau:float , epsilon:float):
        self.Log_prob = list(np.load('Actor.npy'))
        self.vals = list(np.load('Critic.npy'))
        self.rewards = list(np.load('Rewards.npy'))
        self.gamma = gamma 
        self.coef = coef 
        self.v_coef = coef_v
        self.tau = tau 
        self.epsilon = epsilon 
        
    def collect(self , log_props , vals , rewards): 
        self.Log_prob.append(log_props)
        self.vals.append(vals)
        self.rewards.append(rewards)
        np.save('Actor.npy',np.array(self.Log_prob))
        np.save('Critic.npy' , np.array(self.vals))
        np.save('Rewards.npy' , np.array(self.rewards))
        
    def GAE(self): 
        rewards = np.mean(np.load('Rewards.npy') , keepdims=True) / np.load('Rewards.npy')
        print(rewards)
        vals = np.load('Critic.npy')
        R = []
        Gae = 0
        for i in reversed(range(len(self.rewards))): 
            delta = rewards[i] + self.gamma * vals[i-1] * vals[i]
            Gae = delta + self.gamma * self.tau * Gae 
            R.insert(0 , Gae + vals[i])
        return torch.tensor(R)
    
    def Trains(self , optims , models , r):
        models.train()
        optims.zero_grad()
        R = self.GAE()
        vals = torch.tensor(np.load('Critic.npy'))
        Advantage = R - vals
        act = torch.tensor(np.load('Actor.npy'))
        ratio = (torch.exp(act[0].mean() - act[-1].mean()))
        surr1 = ratio * Advantage
        surr2 = torch.clip(ratio , 1-self.epsilon , 1+self.epsilon)
        act_loss = torch.mean(torch.min(surr1 , surr2)*Advantage)
        entropi_bonus = -((torch.log(2*torch.pi*vals)+1)/2)
        critic_loss = torch.mean(torch.square(Advantage))
        all_loss = torch.tensor( -1 * act_loss - self.coef * torch.mean(entropi_bonus + self.v_coef * critic_loss) , requires_grad=True)
        all_loss.backward()
        optims.step()
        torch.save(models.state_dict() , 'PPO.pt')
        
            
            
        