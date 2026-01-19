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

class SmartPhoneAgent(Agent):
    """
    スマートフォンエージェントのクラス
    """
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        self.state = "S"  # 状態を初期化
        self.latency_timer = 0
        self.direction = self.random.choice([(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)])
        self.movement_mode = None  # 移動モードを初期化
        self.movement_timer = 0  # 移動タイマーを初期化
        self.infecting_agent = None  # 感染エージェントを初期化
        self.hotspot_score = 0.0  # ホットスポットスコアを初期化
        self.is_initial_infected = False #　初期感染者フラグ

    def calculate_hotspot_score(self):
        """
        ホットスポットを計算するメソッド
        """
        neighbors = self.model.grid.get_cell_list_contents(
            self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        )

        if not neighbors:
            self.hotspot_score = 0.0
            return
        
        v_agent = np.array(self.direction)
        norm_agent = np.linalg.norm(v_agent)

        if norm_agent == 0:
            self.hotspot_score = 0.0
            return
        
        similarity_scores = []
        for neighbor in neighbors:
            v_neighbor  = np.array(neighbor.direction)
            norm_neighbor = np.linalg.norm(v_neighbor)

            if norm_neighbor == 0:
                continue

            dot_product = np.dot(v_agent, v_neighbor)
            similarity = dot_product / (norm_agent * norm_neighbor)
            similarity_scores.append(similarity)

        if similarity_scores:
            self.hotspot_score = np.mean(similarity_scores)
        else:
            self.hotspot_score = 0.0


    def move(self):
        """
        エージェントの移動メソッド
        """
        #　ホットスポット判定
        is_in_hotspot = self.hotspot_score > self.model.hotspot_threshold

        # エージェントの移動方法を選択
        if self.movement_timer <= 0:
            if is_in_hotspot and self.random.random() < self.model.hotspot_pause_prob:
                self.movement_mode = "PAUSE"
                self.movement_timer = self.random.randint(1, 5)
            else:
                self.movement_mode = self.random.choice(["RW", "SL", "PAUSE"])
                # RW: ランダムウォーク, SL: ステップランダムウォーク, PAUSE: 停止
                self.movement_timer = self.random.randint(1, 5)
            
            if self.movement_mode =="SL":
                self.direction = self.random.choice([(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)])
        
        # RWの実装
        if self.movement_mode == "RW":
            possible_steps = self.model.grid.get_neighborhood(
                self.pos,
                moore=True,
                include_center=False
            )
            empty_steps = [p for p in possible_steps if self.model.grid.is_cell_empty(p)]

            if len(empty_steps) > 0:
                new_position = self.random.choice(empty_steps)
                self.model.grid.move_agent(self, new_position)

        #SLの実装
        elif self.movement_mode == "SL":
            next_pos = (self.pos[0] + self.direction[0], self.pos[1] + self.direction[1])
            if not self.model.grid.out_of_bounds(next_pos) and self.model.grid.is_cell_empty(next_pos):
                self.model.grid.move_agent(self, next_pos)
            # else:
            #     # 移動できない場合はランダムに方向を変える
            #     self.direction = self.random.choice([(0,1),(1,0),(0,-1),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)])
            
        # PAUSEの実装
        elif self.movement_mode == "PAUSE":
            # 停止状態では何もしない
            pass
        # タイマーをデクリメント
        self.movement_timer -= 1

    def update_state(self):
        """
        エージェントの状態を更新するメソッド
        """
        if self.state == "R":
            if self.random.random() < self.model.renewal_rate:
                self.state = "S"
            return
        
        if self.state == "INT":
            self.state = "S"
            return
        
        #回復状態に遷移する条件
        if self.state == "I":
            if self.is_initial_infected:
                return # 初期感染者は回復しない
            if self.random.random() < self.model.recover_rate:
                self.state = "R"
            return
        
        #E状態に遷移する条件
        if self.state == "E":
            is_still_valid = False
            if self.infecting_agent is not None:
                neighbor_cells = self.model.grid.get_neighborhood(self.pos, moore=True)
                neighbors = self.model.grid.get_cell_list_contents(neighbor_cells)
                if self.infecting_agent in neighbors and self.infecting_agent.state == "I":
                    is_still_valid = True
            if is_still_valid:
                self.latency_timer -= 1
                if self.latency_timer <=0:
                    self.state = "I"
                    self.infecting_agent = None
            else:
                self.state = "INT"
                self.infecting_agent = None
            return

        #自分がS状態でない場合は何もしない
        if self.state != "S":
            return
        #周囲のエージェントを取得
        neighbor_cells = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        neighbors = self.model.grid.get_cell_list_contents(neighbor_cells)

        #周囲にいるI状態のエージェントがいるか確認
        infected_neighbors = [agent for agent in neighbors if agent.state == "I"]
        if len(infected_neighbors) > 0:
            contagion_check = self.random.random() < self.model.infection_rate # P_Contagion
            bt_on_check = self.random.random() < self.model.P_BT
            discoverable_check = self.random.random() < self.model.P_D
            accept_check = self.random.random() < self.model.P_acc

            if contagion_check and bt_on_check and discoverable_check and accept_check:
                self.state = "E"
                self.latency_timer = self.model.latency_time
                self.infecting_agent = self.random.choice(infected_neighbors)
            

    def step(self):
        self.calculate_hotspot_score()
        self.move()
        self.update_state()


class BlueToothWormModel(Model):
    """
    BlueToothワームの拡散モデル
    """
    def __init__(self, mum_agents=100, width=100, height=100, infection_rate=0.9,initial_infected=1, latency_time=5,recover_rate=0.05,renewal_rate=0.01, P_BT=1.0, P_D=1.0,P_acc=1.0,hotspot_threshold=0.75, hotspot_pause_prob=0.9):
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
        self.hotspot_threshold = hotspot_threshold
        self.hotspot_pause_prob = hotspot_pause_prob

        self.datacollector = DataCollector(
            model_reporters={
                "S": compute_S,
                "E": compute_E,
                "I": compute_I,
                "R": compute_R,
                "INT": compute_INT
            }
        )

        for i in range(self.mum_agents):
            a = SmartPhoneAgent(i, self)
            self.schedule.add(a)
            pos = self.random.choice(list(self.grid.empties))
            self.grid.place_agent(a, pos)
        
        #初期感染者の設定
        infected_agents = self.random.sample(self.schedule.agents, initial_infected)
        for agent in infected_agents:
            agent.state = "I"
            agent.is_initial_infected = True
            self.initial_infected_positions.append(agent.pos)
    

    def step(self):
        """
        モデルのステップを実行するメソッド
        """
        self.datacollector.collect(self)
        self.schedule.step()

def save_grid_image(model, filename):
    """
    グリッドの状態を画像として保存する関数
    """

    color_map = {
        "S": 'blue',
        "E": 'blue',
        "I": 'red',
        "R": 'blue',
        "INT": 'blue'
    }

    agent_data = []

    for agent in model.schedule.agents:
        if agent.pos:
            agent_data.append({
                "x": agent.pos[0],
                "y": agent.pos[1],
                "color": color_map.get(agent.state, 'gray')
            })
    
    if not agent_data:
        print("描画するエージェントがいません。") 
        return
    
    df = pd.DataFrame(agent_data)

    plt.figure(figsize=(10,10))
    infected_df = df[df['color'] == 'red']
    uninfected_df = df[df['color'] == 'blue']

    plt.scatter(uninfected_df['x'], uninfected_df['y'], c='blue', s=15, label='Not Infected')
    plt.scatter(infected_df['x'], infected_df['y'], c='red', s=15, label='Infected')

    plt.legend(loc='upper right') 

    plt.title(f"Grid State at Step {model.schedule.steps}")
    plt.xlim(-1, model.grid.width)
    plt.ylim(-1, model.grid.height)
    plt.xticks(range(0, model.grid.width, 10))
    plt.yticks(range(0, model.grid.height, 10))
    plt.grid(True)

    plt.savefig(filename)
    plt.close()
    print(f"グリッドの状態を{filename}に保存しました。")

def save_hotspot_image(model, filename):
    """
    ホットスポットの状態を画像として保存する関数
    """
    agent_data = []
    threshold = model.hotspot_threshold

    for agent in model.schedule.agents:
        if agent.pos:
            # ホットスポット内にいるエージェントはオレンジ色にする
            color = 'orange' if agent.hotspot_score > threshold else 'lightgray'
            size = 20 if agent.hotspot_score > threshold else 10
            
            agent_data.append({
                "x": agent.pos[0],
                "y": agent.pos[1],
                "color": color,
                "size": size
            })
    
    if not agent_data:
        print("描画するエージェントがいません。") 
        return
    
    df = pd.DataFrame(agent_data)
    
    plt.figure(figsize=(10, 10))
    
    hotspot_df = df[df['color'] == 'orange']
    normal_df = df[df['color'] == 'lightgray']

    # 通常エージェントを先に描画
    plt.scatter(normal_df['x'], normal_df['y'], c=normal_df['color'], s=normal_df['size'], label='Normal')
    # ホットスポットエージェントを後から描画（手前に表示される）
    plt.scatter(hotspot_df['x'], hotspot_df['y'], c=hotspot_df['color'], s=hotspot_df['size'], label=f'Hotspot (Score > {threshold})')
    
    plt.legend(loc='upper right')
    plt.title(f"Hotspot Distribution at Step {model.schedule.steps}")
    plt.xlim(-1, model.grid.width)
    plt.ylim(-1, model.grid.height)
    plt.grid(True)

    plt.savefig(filename)
    plt.close()
    
def generate_distribution_frame(model, target_state, cmap, output_dir):
    """
    指定された状態のエージェントの位置を「点」で描画する（分布図）。
    """
    grid_data = np.zeros((model.grid.width, model.grid.height))
    for agent in model.schedule.agents:
        if agent.pos and agent.state == target_state:
            grid_data[agent.pos[1]][agent.pos[0]] = 1.0
    
    plt.figure(figsize=(8, 8))
    plt.imshow(grid_data.T, cmap=cmap, interpolation='nearest', origin='lower')
    plt.title(f"{target_state} Distribution at Step {model.schedule.steps}", fontsize=16)
    plt.xticks([])
    plt.yticks([])
    filename = f"{output_dir}/frame_{model.schedule.steps:04d}.png"
    plt.savefig(filename)
    plt.close()

def generate_density_heatmap_frame(model, target_state, cmap, output_dir, block_size=10, v_max=10):
    """
    指定された状態のエージェントの「密度」を計算し、ヒートマップとして保存する。
    """
    width_in_blocks = model.grid.width // block_size
    height_in_blocks = model.grid.height // block_size
    density_grid = np.zeros((width_in_blocks, height_in_blocks))

    for agent in model.schedule.agents:
        if agent.pos and agent.state == target_state:
            x, y = agent.pos
            block_x = x // block_size
            block_y = y // block_size
            if block_x < width_in_blocks and block_y < height_in_blocks:
                density_grid[block_x][block_y] += 1
    
    plt.figure(figsize=(8, 8))
    plt.imshow(density_grid.T, cmap=cmap, interpolation='nearest', origin='lower', vmin=0, vmax=v_max)
    plt.colorbar(label=f'Number of {target_state} Agents per Block')
    plt.title(f"{target_state} Density at Step {model.schedule.steps}", fontsize=16)
    plt.xticks([])
    plt.yticks([])
    
    filename = f"{output_dir}/frame_{model.schedule.steps:04d}.png"
    plt.savefig(filename)
    plt.close()

def create_gif(frame_dir, output_filename, duration=100):
    """
    指定フォルダ(frame_dir)内の画像からGIFアニメーションを作成する。
    """
    images = []
    filenames = sorted(os.listdir(frame_dir))
    for filename in filenames:
        if filename.endswith('.png'):
            images.append(imageio.imread(os.path.join(frame_dir, filename)))
    imageio.mimsave(output_filename, images, duration=duration, loop=0)
    print(f"GIFアニメーションを{output_filename}に保存しました。")

# モデルの実行
# モデルの実行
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
                                     hotspot_threshold=0.75, hotspot_pause_prob=0.9)

        print("シミュレーションを開始します...")
        save_grid_image(model, os.path.join(output_base_dir, f'initial_state_agent_{agent_num}.png'))

        for i in range(simulation_steps):
            model.step()

            hotspot_filename = f"{frame_dirs['hotspot']}/frame_{i:04d}.png"
            save_hotspot_image(model, hotspot_filename)

            generate_distribution_frame(model, 'S', 'Blues', frame_dirs['dist_S'])
            generate_distribution_frame(model, 'I', 'Reds', frame_dirs['dist_I'])
            generate_distribution_frame(model, 'R', 'Greens', frame_dirs['dist_R'])
            
            generate_density_heatmap_frame(model, 'S', 'Blues', frame_dirs['density_S'], v_max=50)
            generate_density_heatmap_frame(model, 'I', 'Reds', frame_dirs['density_I'], v_max=15)
            generate_density_heatmap_frame(model, 'R', 'Greens', frame_dirs['density_R'], v_max=15)

            if (i+1) % 50 == 0:
                print(f"ステップ {i+1}/{simulation_steps} 完了 (Agents: {agent_num})")

        print("シミュレーションが完了しました。")
        save_grid_image(model, os.path.join(output_base_dir, f'final_state_agent_{agent_num}.png'))

        print("GIFを作成しています...")
        create_gif(frame_dirs['hotspot'], os.path.join(output_base_dir, f'hotspot_evolution_{agent_num}.gif'))
        create_gif(frame_dirs['dist_S'], os.path.join(output_base_dir, f's_evolution_agent_{agent_num}.gif'))
        create_gif(frame_dirs['dist_I'], os.path.join(output_base_dir, f'i_evolution_agent_{agent_num}.gif'))
        create_gif(frame_dirs['dist_R'], os.path.join(output_base_dir, f'r_evolution_agent_{agent_num}.gif'))
        create_gif(frame_dirs['density_S'], os.path.join(output_base_dir, f's_evolution_density_agent_{agent_num}.gif'))
        create_gif(frame_dirs['density_I'], os.path.join(output_base_dir, f'i_evolution_density_agent_{agent_num}.gif'))
        create_gif(frame_dirs['density_R'], os.path.join(output_base_dir, f'r_evolution_density_agent_{agent_num}.gif'))

        for d in frame_dirs.values():
            shutil.rmtree(d)

        results = model.datacollector.get_model_vars_dataframe()
        results.plot()
        plt.title(f"Bluetooth Worm Model Results (Agents: {agent_num})")
        plt.xlabel("Step")
        plt.ylabel("Number of Agents")
        plt.xlim(0, simulation_steps)
        plt.grid(True)
        
        output_filename = os.path.join(output_base_dir, f'plot_agent_{agent_num}.png')
        plt.savefig(output_filename)
        plt.close()
        print(f"時系列グラフを {output_filename} に保存しました。")
        
    print("\nすべてのエージェント数でのシミュレーションが完了しました。")