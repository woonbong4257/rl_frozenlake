import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output

env = gym.make("FrozenLake-v1", render_mode="rgb_array")

state, info = env.reset()

done = False
while not done:
    action = env.action_space.sample()
    state, reward, terminated, truncated, info = env.step(action)        
    
    plt.imshow(env.render())
    plt.axis('off')  
    clear_output(wait=True)
    plt.show()

    if truncated:
        done = True
        print('Timeout :', truncated, terminated, state)

    if terminated:
        done = True
        result = 'Goal' if state == 15 else 'Hole'
        print(f'Result :{result}', truncated, terminated, state)    

env.close()