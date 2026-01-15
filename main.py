from dotenv import load_dotenv
from sai_rl import SAIClient
from stable_baselines3 import PPO

load_dotenv()

sai = SAIClient(comp_id="pong")
env = sai.make_env()

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=2048)

sai.benchmark(model)
sai.submit("My First Squid Model", model)
env.close()
