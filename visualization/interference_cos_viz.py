from mesa import Model, Agent
from mesa.time import RandomActivation
from mesa.datacollection import DataCollector
from mesa.space import SingleGrid
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
import os
import imageio
import shutil

# --- データ収集用の関数 ---
def compute_S(model):
    return sum(1 for agent in model.schedule.agents if agent.state =="S")
def compute_E(model):
    return sum(1 for agent in model.schedule.agents if agent.state =="E")
def compute_I(model):
    return sum(1 for agent in model.schedule.agents if agent.state =="I")
def compute_R(model):
    return sum(1 for agent in model.schedule.agents if agent.state =="R")
def compute_INT(model):
    return sum(1 for agent in model.schedule.agents if agent.state =="INT")

# --- エージェントのクラス ---
class SmartPhoneAgent(Agent):
    """
    スマートフォンエージェントのクラス
    """
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        self.state = "S"
        self.latency_timer = 0
        self.direction = self.random.choice([(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)])
        self.movement_mode = None
        self.movement_timer = 0
        self.infecting_agent = None
        self.is_initial_infected = False

    def move(self):
        """
        エージェントの移動メソッド。
        最寄りのホットスポットに向かうように、コサイン類似度で重み付けされた移動を行う。
        """
        is_in_hotspot = False
        nearest_hotspot_pos = None

        # 1. 最寄りのホットスポットを探し、近くにいるかを判定
        if self.model.hotspots:
            my_pos = np.array(self.pos)
            # 各ホットスポットまでの距離を計算
            distances = [np.linalg.norm(my_pos - np.array(h_pos)) for h_pos in self.model.hotspots]
            min_distance = np.min(distances)
            
            # ホットスポットの半径内にいるか判定
            if min_distance < self.model.hotspot_radius:
                is_in_hotspot = True
            
            # 後で方向計算に使うため、最も近いホットスポットの座標を保持
            nearest_hotspot_pos = self.model.hotspots[np.argmin(distances)]

        # 2. 移動モードの決定
        if self.movement_timer <= 0:
            # ホットスポット半径内にいれば、一定確率で停止する
            if is_in_hotspot and self.random.random() < self.model.hotspot_pause_prob:
                self.movement_mode = "PAUSE"
                self.movement_timer = self.random.randint(1, 5)
            else:
                self.movement_mode = self.random.choice(["RW", "SL", "PAUSE"])
                self.movement_timer = self.random.randint(1, 5)
            
            # SLモードの場合、次の進行方向をホットスポットを考慮して決定
            if self.movement_mode == "SL":
                all_directions = [(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)]
                # ホットスポットが設定されている場合
                if nearest_hotspot_pos is not None:
                    vector_to_hotspot = np.array(nearest_hotspot_pos) - np.array(self.pos)
                    norm_to_hotspot = np.linalg.norm(vector_to_hotspot)
                    
                    if norm_to_hotspot > 0: # ホットスポット上にいなければ計算
                        weights = []
                        for d in all_directions:
                            vec_d = np.array(d)
                            # 各方向ベクトルとホットスポットへのベクトルのコサイン類似度を計算
                            similarity = np.dot(vector_to_hotspot, vec_d) / (norm_to_hotspot * np.linalg.norm(vec_d))
                            # 類似度を非負の重みに変換
                            weights.append(similarity + 1.1)
                        # 重みに基づいて次の方向を確率的に選択
                        self.direction = self.random.choices(all_directions, weights=weights, k=1)[0]
                    else: # ホットスポット上にいる場合はランダム
                        self.direction = self.random.choice(all_directions)
                else: # ホットスポットがない場合はランダム
                    self.direction = self.random.choice(all_directions)

        # 3. 移動の実行
        if self.movement_mode == "RW":
            possible_steps = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
            empty_steps = [p for p in possible_steps if self.model.grid.is_cell_empty(p)]

            if empty_steps:
                # ホットスポットが設定されている場合
                if nearest_hotspot_pos is not None:
                    vector_to_hotspot = np.array(nearest_hotspot_pos) - np.array(self.pos)
                    norm_to_hotspot = np.linalg.norm(vector_to_hotspot)

                    if norm_to_hotspot > 0: # ホットスポット上にいなければ計算
                        weights = []
                        for step_pos in empty_steps:
                            vector_to_step = np.array(step_pos) - np.array(self.pos)
                            # 各移動候補へのベクトルとホットスポットへのベクトルのコサイン類似度を計算
                            similarity = np.dot(vector_to_hotspot, vector_to_step) / (norm_to_hotspot * np.linalg.norm(vector_to_step))
                            weights.append(similarity + 1.1)
                        
                        if sum(weights) > 0:
                                new_position = self.random.choices(empty_steps, weights=weights, k=1)[0]
                                self.model.grid.move_agent(self, new_position)
                        else: # 念のため
                            new_position = self.random.choice(empty_steps)
                            self.model.grid.move_agent(self, new_position)
                    else: # ホットスポット上にいる場合はランダム
                        new_position = self.random.choice(empty_steps)
                        self.model.grid.move_agent(self, new_position)
                else: # ホットスポットがない場合はランダム
                    new_position = self.random.choice(empty_steps)
                    self.model.grid.move_agent(self, new_position)

        elif self.movement_mode == "SL":
            next_pos = (self.pos[0] + self.direction[0], self.pos[1] + self.direction[1])
            if not self.model.grid.out_of_bounds(next_pos) and self.model.grid.is_cell_empty(next_pos):
                self.model.grid.move_agent(self, next_pos)
        
        elif self.movement_mode == "PAUSE":
            pass
        
        self.movement_timer -= 1

    # --- update_stateメソッド ---
    def update_state(self):
        if self.state == "R":
            if self.random.random() < self.model.renewal_rate: 
                self.state = "S"
            return
        
        if self.state == "INT":
            self.state = "S"
            return
        
        if self.state == "I":
            if not self.is_initial_infected and self.random.random() < self.model.recover_rate:
                   self.state = "R"
            return
            
        if self.state == "E":
            is_still_valid = False
            if self.infecting_agent is not None:
                neighbors = self.model.grid.get_cell_list_contents(self.model.grid.get_neighborhood(self.pos, moore=True))
                if self.infecting_agent in neighbors and self.infecting_agent.state == "I": 
                    is_still_valid = True
            
            if is_still_valid:
                self.latency_timer -= 1
                if self.latency_timer <= 0:
                    self.state = "I"
                    self.infecting_agent = None
            else:
                self.state = "INT"
                self.infecting_agent = None
            return

        # 1. 感染源(I)が近くにいるか？
        contact_radius = 1 
        neighbor_cells = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False, radius=contact_radius)
        neighbors = self.model.grid.get_cell_list_contents(neighbor_cells)
        
        infected_neighbors = [agent for agent in neighbors if agent.state == "I"]
        
        if len(infected_neighbors) > 0:
            # 2. 干渉係数を計算
            interference_factor = self.calculate_interference_factor()
            
            # 3. 実効感染率を計算
            effective_infection_rate = self.model.infection_rate * interference_factor
            
            # 4. 判定
            contagion_check = self.random.random() < effective_infection_rate
            bt_on_check = self.random.random() < self.model.P_BT
            discoverable_check = self.random.random() < self.model.P_D
            accept_check = self.random.random() < self.model.P_acc

            if contagion_check and bt_on_check and discoverable_check and accept_check:
                self.state = "E"
                self.latency_timer = self.model.latency_time
                self.infecting_agent = self.random.choice(infected_neighbors)

    def calculate_interference_factor(self):
        """
        周囲のエージェント数に基づいて干渉係数（通信成功率）を計算する。
        画像のグラフのような「指数関数的な減衰」を再現。
        """
        # --- パラメータ設定 ---
        radius = 5                # 検知半径 (m)
        interference_threshold = 5 # 干渉が起き始める人数
        min_success_rate = 0.01    # どんなに混んでも最低1%は成功するとする
        
        # 減衰率 (0.0 ~ 1.0)
        decay_rate = 0.85 

        # 指定半径(5m)以内のエージェントを取得
        neighbors = self.model.grid.get_neighbors(self.pos, moore=True, include_center=False, radius=radius)
        num_neighbors = len(neighbors)

        # --- 干渉係数の計算 (指数関数モデル) ---
        if num_neighbors <= interference_threshold:
            # しきい値以下なら干渉なし
            return 1.0
        
        else:
            # しきい値を超えた分だけ計算
            excess_agents = num_neighbors - interference_threshold
            
            # 計算式: 減衰率の「超過人数」乗
            factor = decay_rate ** excess_agents
            
            # 最低値を下回らないようにする
            return max(factor, min_success_rate)

            
    def step(self):
        self.move()
        self.update_state()

# --- モデルのクラス ---
class BlueToothWormModel(Model):
    """
    BlueToothワームの拡散モデル
    """
    def __init__(self, mum_agents=100, width=100, height=100, infection_rate=0.9,initial_infected=1, latency_time=5,recover_rate=0.05,renewal_rate=0.01, P_BT=1.0, P_D=1.0,P_acc=1.0, hotspot_pause_prob=0.9, num_hotspots=5, hotspot_radius=5):
        super().__init__()
        self.mum_agents = mum_agents
        self.infection_rate = infection_rate
        self.latency_time = latency_time
        self.recover_rate = recover_rate
        self.renewal_rate = renewal_rate
        self.P_BT = P_BT
        self.P_D = P_D
        self.P_acc = P_acc
        self.grid = SingleGrid(width, height, torus=True)
        self.schedule = RandomActivation(self)
        self.initial_infected_positions = []
        self.hotspot_pause_prob = hotspot_pause_prob
        
        self.num_hotspots = num_hotspots
        self.hotspot_radius = hotspot_radius
        self.hotspots = [] # ホットスポットの座標リスト

        self.datacollector = DataCollector(
            model_reporters={
                "S": compute_S, "E": compute_E, "I": compute_I,
                "R": compute_R, "INT": compute_INT
            }
        )
        
        # エージェントの作成と配置
        for i in range(self.mum_agents):
            a = SmartPhoneAgent(i, self)
            self.schedule.add(a)
            pos = self.random.choice(list(self.grid.empties))
            self.grid.place_agent(a, pos)
        
        if self.grid.exists_empty_cells():
            possible_locations = list(self.grid.empties)
            num_to_select = min(self.num_hotspots, len(possible_locations))
            self.hotspots = self.random.sample(possible_locations, num_to_select)
        
        # 初期感染者の設定
        infected_agents = self.random.sample(self.schedule.agents, initial_infected)
        for agent in infected_agents:
            agent.state = "I"
            agent.is_initial_infected = True
            self.initial_infected_positions.append(agent.pos)
    
    def step(self):
        self.datacollector.collect(self)
        self.schedule.step()

def save_grid_image(model, filename):
    color_map = {"S": 'blue', "E": 'blue', "I": 'red', "R": 'blue', "INT": 'blue'}
    agent_data = [{"x": agent.pos[0], "y": agent.pos[1], "color": color_map.get(agent.state, 'gray')} for agent in model.schedule.agents if agent.pos]
    if not agent_data: return
    df = pd.DataFrame(agent_data)
    plt.figure(figsize=(10,10)); infected_df = df[df['color'] == 'red']; uninfected_df = df[df['color'] == 'blue']
    plt.scatter(uninfected_df['x'], uninfected_df['y'], c='blue', s=15, label='Not Infected')
    plt.scatter(infected_df['x'], infected_df['y'], c='red', s=15, label='Infected')
    plt.legend(loc='upper right'); plt.title(f"Grid State at Step {model.schedule.steps}"); plt.xlim(-1, model.grid.width); plt.ylim(-1, model.grid.height); plt.xticks(range(0, model.grid.width, 10)); plt.yticks(range(0, model.grid.height, 10)); plt.grid(True)
    plt.savefig(filename); plt.close(); print(f"グリッドの状態を{filename}に保存しました。")

def save_hotspot_image(model, filename):
    """ホットスポットの状態を画像として保存する関数"""
    agent_data = []
    # ホットスポット付近にいるエージェントをオレンジ色にする
    for agent in model.schedule.agents:
        if agent.pos:
            is_in_hotspot = False
            if model.hotspots:
                my_pos = np.array(agent.pos)
                min_distance = np.min([np.linalg.norm(my_pos - np.array(h_pos)) for h_pos in model.hotspots])
                if min_distance < model.hotspot_radius:
                    is_in_hotspot = True
            color = 'orange' if is_in_hotspot else 'lightgray'
            size = 20 if is_in_hotspot else 10
            agent_data.append({"x": agent.pos[0], "y": agent.pos[1], "color": color, "size": size})
    
    if not agent_data: return
    df = pd.DataFrame(agent_data)
    plt.figure(figsize=(10, 10))
    hotspot_df = df[df['color'] == 'orange']; normal_df = df[df['color'] == 'lightgray']
    plt.scatter(normal_df['x'], normal_df['y'], c=normal_df['color'], s=normal_df['size'], label='Normal')
    plt.scatter(hotspot_df['x'], hotspot_df['y'], c=hotspot_df['color'], s=hotspot_df['size'], label=f'Near Hotspot (Radius < {model.hotspot_radius})')
    
    if model.hotspots:
        hotspot_x = [pos[0] for pos in model.hotspots]
        hotspot_y = [pos[1] for pos in model.hotspots]
        plt.scatter(hotspot_x, hotspot_y, c='yellow', marker='*', s=300, edgecolor='black', label='Hotspots', zorder=5) # zorderで最前面に

    plt.legend(loc='upper right'); plt.title(f"Hotspot Distribution at Step {model.schedule.steps}"); plt.xlim(-1, model.grid.width); plt.ylim(-1, model.grid.height); plt.grid(True)
    plt.savefig(filename); plt.close()
    
def generate_distribution_frame(model, target_state, cmap, output_dir):
    grid_data = np.zeros((model.grid.width, model.grid.height))
    for agent in model.schedule.agents:
        if agent.pos and agent.state == target_state: grid_data[agent.pos[1]][agent.pos[0]] = 1.0
    plt.figure(figsize=(8, 8)); plt.imshow(grid_data.T, cmap=cmap, interpolation='nearest', origin='lower'); plt.title(f"{target_state} Distribution at Step {model.schedule.steps}", fontsize=16); plt.xticks([]); plt.yticks([])
    filename = f"{output_dir}/frame_{model.schedule.steps:04d}.png"; plt.savefig(filename); plt.close()

def generate_density_heatmap_frame(model, target_state, cmap, output_dir, block_size=10, v_max=10):
    width_in_blocks = model.grid.width // block_size; height_in_blocks = model.grid.height // block_size; density_grid = np.zeros((width_in_blocks, height_in_blocks))
    for agent in model.schedule.agents:
        if agent.pos and agent.state == target_state:
            x, y = agent.pos; block_x = x // block_size; block_y = y // block_size
            if block_x < width_in_blocks and block_y < height_in_blocks: density_grid[block_x][block_y] += 1
    plt.figure(figsize=(8, 8)); plt.imshow(density_grid.T, cmap=cmap, interpolation='nearest', origin='lower', vmin=0, vmax=v_max); plt.colorbar(label=f'Number of {target_state} Agents per Block'); plt.title(f"{target_state} Density at Step {model.schedule.steps}", fontsize=16); plt.xticks([]); plt.yticks([])
    filename = f"{output_dir}/frame_{model.schedule.steps:04d}.png"; plt.savefig(filename); plt.close()

def create_gif(frame_dir, output_filename, duration=100):
    images = []; filenames = sorted(os.listdir(frame_dir))
    for filename in filenames:
        if filename.endswith('.png'): images.append(imageio.imread(os.path.join(frame_dir, filename)))
    imageio.mimsave(output_filename, images, duration=duration, loop=0); print(f"GIFアニメーションを{output_filename}に保存しました。")

# --- モデルの実行部分 ---
if __name__ == "__main__":
    output_base_dir = "result"
    os.makedirs(output_base_dir, exist_ok=True) 

    agent_counts = range(1000, 9001, 1000)
    simulation_steps = 1000

    for agent_num in agent_counts:
        print(f"\n--- エージェント数: {agent_num} のシミュレーションを開始します ---")

        frame_dirs = {
            'dist_S': os.path.join(output_base_dir, 's_dist_frames'), 
            'dist_I': os.path.join(output_base_dir, 'i_dist_frames'), 
            'dist_R': os.path.join(output_base_dir, 'r_dist_frames'), 
            'density_S': os.path.join(output_base_dir, 's_density_frames'), 
            'density_I': os.path.join(output_base_dir, 'i_density_frames'), 
            'density_R': os.path.join(output_base_dir, 'r_density_frames'), 
            'hotspot': os.path.join(output_base_dir, 'hotspot_frames')
        }
        for d in frame_dirs.values():
            if os.path.exists(d): shutil.rmtree(d)
            os.makedirs(d)

        model = BlueToothWormModel(mum_agents=agent_num, width=100, height=100, 
                                     infection_rate=0.9, 
                                     initial_infected=1, latency_time=5,    
                                     recover_rate=0.03, renewal_rate=0.01,
                                     hotspot_pause_prob=0.9,
                                     num_hotspots=5,   
                                     hotspot_radius=3) 
        
        print("シミュレーションを開始します...")
        save_grid_image(model, os.path.join(output_base_dir, f'initial_state_calculate_{agent_num}.png'))

        for i in range(simulation_steps):
            model.step()
            hotspot_filename = f"{frame_dirs['hotspot']}/frame_{i:04d}.png"; save_hotspot_image(model, hotspot_filename)
            generate_distribution_frame(model, 'S', 'Blues', frame_dirs['dist_S']); generate_distribution_frame(model, 'I', 'Reds', frame_dirs['dist_I']); generate_distribution_frame(model, 'R', 'Greens', frame_dirs['dist_R'])
            generate_density_heatmap_frame(model, 'S', 'Blues', frame_dirs['density_S'], v_max=50); generate_density_heatmap_frame(model, 'I', 'Reds', frame_dirs['density_I'], v_max=15); generate_density_heatmap_frame(model, 'R', 'Greens', frame_dirs['density_R'], v_max=15)
            if (i+1) % 50 == 0: print(f"ステップ {i+1}/{simulation_steps} 完了 (Agents: {agent_num})")

        print("シミュレーションが完了しました。")
        save_grid_image(model, os.path.join(output_base_dir, f'final_state_cosine_calculate_{agent_num}.png'))
        
        print("GIFを作成しています...")

        create_gif(frame_dirs['hotspot'], os.path.join(output_base_dir, f'hotspot_evolution_calculate_{agent_num}.gif'))
        create_gif(frame_dirs['dist_S'], os.path.join(output_base_dir, f's_evolution_cosine_calculate_{agent_num}.gif'))
        create_gif(frame_dirs['dist_I'], os.path.join(output_base_dir, f'i_evolution_cosine_calculate_{agent_num}.gif'))
        create_gif(frame_dirs['dist_R'], os.path.join(output_base_dir, f'r_evolution_cosine_calculate_{agent_num}.gif'))
        create_gif(frame_dirs['density_S'], os.path.join(output_base_dir, f's_evolution_density_cosine_calculate_{agent_num}.gif'))
        create_gif(frame_dirs['density_I'], os.path.join(output_base_dir, f'i_evolution_density_cosine_calculate_{agent_num}.gif'))
        create_gif(frame_dirs['density_R'], os.path.join(output_base_dir, f'r_evolution_density_cosine_calculate_{agent_num}.gif'))
        
        for d in frame_dirs.values(): shutil.rmtree(d)

        results = model.datacollector.get_model_vars_dataframe()
        results.plot(); plt.title(f"Bluetooth Worm Model Results (Agents: {agent_num})"); plt.xlabel("Step"); plt.ylabel("Number of Agents"); plt.xlim(0, simulation_steps); plt.grid(True)

        output_filename = os.path.join(output_base_dir, f'plot_cosine_calculate_{agent_num}.png')
        plt.savefig(output_filename)
        plt.close()

        print(f"時系列グラフを {output_filename} に保存しました。")
    
    print("\nすべてのエージェント数でのシミュレーションが完了しました。")
