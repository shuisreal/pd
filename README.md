import tkinter as tk
from tkinter import messagebox
import heapq
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import random
import string

# --- 1. Tạo và Định nghĩa Đồ thị 15 điểm ---

# 15 điểm từ A đến O
NODES = list(string.ascii_uppercase)[:15]
NUM_NODES = len(NODES)

def create_random_graph(num_nodes):
    """
    Tạo đồ thị có trọng số ngẫu nhiên với NUM_NODES đỉnh, 
    đảm bảo đồ thị có tính liên thông cơ bản.
    """
    graph = {node: [] for node in NODES}
    
    # Tạo các cạnh ngẫu nhiên và đảm bảo đồ thị có ít nhất 1 đường đi giữa các node
    for i in range(num_nodes):
        u_node = NODES[i]
        
        # Đảm bảo mỗi node có ít nhất 1-3 cạnh đi ra
        for _ in range(random.randint(1, 3)):
            # Chọn node kề v ngẫu nhiên (tránh cạnh lặp và cạnh với chính nó)
            v_node = random.choice(NODES)
            
            # Đảm bảo chọn một node kề hợp lệ
            is_valid_neighbor = False
            while not is_valid_neighbor:
                if v_node == u_node:
                    v_node = random.choice(NODES)
                    continue
                # Kiểm tra xem cạnh đã tồn tại trong danh sách kề của u chưa
                if any(v_node == neighbor[0] for neighbor in graph[u_node]):
                    v_node = random.choice(NODES)
                    continue
                is_valid_neighbor = True
            
            # Trọng số ngẫu nhiên từ 1 đến 15
            weight = random.randint(1, 15)
            
            # Đồ thị vô hướng (thêm cạnh cả hai chiều)
            graph[u_node].append((v_node, weight))
            
            # Kiểm tra và thêm cạnh ngược lại
            if u_node not in [n[0] for n in graph[v_node]]:
                 graph[v_node].append((u_node, weight))
                 
    return graph

# Tạo đồ thị ngẫu nhiên 15 điểm
GRAPH_DATA = create_random_graph(NUM_NODES)

# --- 2. Cấu trúc dữ liệu và Thuật toán (Giữ nguyên) ---

# Hàm này chỉ để tạo ra các cấu trúc cho mục đích phân tích, không dùng trong Dijkstra chính
def create_matrices(graph_data):
    """Tạo Ma trận Trọng số và Danh sách Cạnh từ Danh sách Kề."""
    node_to_index = {node: i for i, node in enumerate(NODES)}
    size = len(NODES)
    
    matrix = np.full((size, size), float('inf'))
    np.fill_diagonal(matrix, 0)
    
    edge_list = []
    
    for u_node, neighbors in graph_data.items():
        u_index = node_to_index[u_node]
        for v_node, weight in neighbors:
            v_index = node_to_index[v_node]
            matrix[u_index, v_index] = weight
            
            if (v_node, u_node, weight) not in edge_list:
                 edge_list.append((u_node, v_node, weight))
                 
    return matrix, edge_list

WEIGHT_MATRIX, EDGE_LIST = create_matrices(GRAPH_DATA)

def dijkstra_algorithm(graph, start_node, end_node):
    """Thực hiện thuật toán Dijkstra."""
    distances = {node: float('inf') for node in graph}
    distances[start_node] = 0
    predecessors = {node: None for node in graph}
    priority_queue = [(0, start_node)]
    shortest_path_edges = [] 

    while priority_queue:
        current_distance, current_node = heapq.heappop(priority_queue)
        
        if current_distance > distances[current_node]:
            continue
            
        for neighbor, weight in graph[current_node]:
            distance = current_distance + weight
            
            if distance < distances[neighbor]:
                distances[neighbor] = distance
                predecessors[neighbor] = current_node
                heapq.heappush(priority_queue, (distance, neighbor))

    # Xây dựng đường đi
    path = []
    current = end_node
    while current:
        path.append(current)
        if predecessors[current] is not None:
             shortest_path_edges.append((predecessors[current], current))
        current = predecessors[current]
        if current == start_node:
             path.append(start_node)
             break
        elif current is None and path and path[-1] != start_node:
             path = []
             break
            
    final_path = path[::-1] if path and path[0] == start_node else []
    shortest_path_edges.reverse()
    
    return final_path, distances[end_node], shortest_path_edges

# --- 3. Trực quan hóa Đồ thị (NetworkX) ---

def draw_graph(path_edges=[], start_node=None, end_node=None):
    """Vẽ đồ thị và làm nổi bật đường đi ngắn nhất."""
    plt.figure(figsize=(8, 7)) 
    G = nx.Graph()
    
    for u, neighbors in GRAPH_DATA.items():
        for v, weight in neighbors:
            G.add_edge(u, v, weight=weight)
            
    pos = nx.spring_layout(G, k=0.5, iterations=50) # Bố cục ngẫu nhiên

    # Màu sắc mặc định và tô sáng nodes quan trọng
    node_colors = ['lightblue'] * NUM_NODES
    start_index = NODES.index(start_node) if start_node in NODES else -1
    end_index = NODES.index(end_node) if end_node in NODES else -1
    
    if start_index != -1: node_colors[start_index] = 'green' # Điểm bắt đầu
    if end_index != -1: node_colors[end_index] = 'red'     # Điểm kết thúc

    # Vẽ Nodes
    nx.draw_networkx_nodes(G, pos, node_size=600, node_color=node_colors)
    
    # Vẽ Edges (Mặc định)
    nx.draw_networkx_edges(G, pos, alpha=0.5, edge_color='gray')
    
    # Highlight đường đi ngắn nhất
    if path_edges:
        nx.draw_networkx_edges(G, pos, edgelist=path_edges, width=3, edge_color='red')

    # Labels (Tên Node)
    nx.draw_networkx_labels(G, pos, font_weight='bold')
    
    # Labels Trọng số
    edge_labels = nx.get_edge_attributes(G, 'weight')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
    
    plt.title(f"Đồ thị 15 Đỉnh (A-O) - Đường đi ngắn nhất")
    plt.axis('off')
    plt.show() # Hiển thị đồ thị 

# --- 4. Giao diện Tkinter (GUI) ---

def find_path_and_display():
    start = start_var.get().upper()
    end = end_var.get().upper()
    
    if start not in NODES or end not in NODES:
        messagebox.showerror("Lỗi", "Điểm bắt đầu hoặc kết thúc không hợp lệ!")
        return

    # 1. Chạy thuật toán
    path, cost, path_edges = dijkstra_algorithm(GRAPH_DATA, start, end)
    
    # 2. Hiển thị kết quả trong GUI
    if cost == float('inf'):
        path_result.set(f"Không tìm thấy đường đi từ {start} đến {end}.")
        cost_result.set("Chi phí: Vô cùng (Không có đường)")
        messagebox.showinfo("Kết quả", "Không tìm thấy đường đi.")
    else:
        path_result.set(f"Đường đi ngắn nhất: {' -> '.join(path)}")
        cost_result.set(f"Chi phí ngắn nhất: {cost}")
        # messagebox.showinfo("Thành công", f"Đường đi: {' -> '.join(path)}, Chi phí: {cost}")
    
    # 3. Vẽ đồ thị
    draw_graph(path_edges, start, end)
    
# Cài đặt cửa sổ chính
root = tk.Tk()
root.title("Demo Dijkstra: 15 Điểm (A-O)")

# Biến lưu trữ input/output
# Node mặc định là A và O
start_var = tk.StringVar(root, value='A')
end_var = tk.StringVar(root, value='O')
path_result = tk.StringVar()
cost_result = tk.StringVar()

# --- Thiết lập Widget ---

tk.Label(root, text="TÌM ĐƯỜNG NGẮN NHẤT (15 ĐIỂM)", font=('Arial', 14, 'bold')).grid(row=0, column=0, columnspan=2, pady=10)

# Input Start Node
tk.Label(root, text="Điểm Bắt đầu:").grid(row=1, column=0, padx=10, pady=5, sticky='w')
tk.OptionMenu(root, start_var, *NODES).grid(row=1, column=1, padx=10, pady=5, sticky='ew')

# Input End Node
tk.Label(root, text="Điểm Kết thúc:").grid(row=2, column=0, padx=10, pady=5, sticky='w')
tk.OptionMenu(root, end_var, *NODES).grid(row=2, column=1, padx=10, pady=5, sticky='ew')

# Nút tìm đường
tk.Button(root, text="Tìm & Vẽ Đường đi", command=find_path_and_display, bg='#4CAF50', fg='white').grid(row=3, column=0, columnspan=2, pady=10)

# Ẩn nút "Xem Cấu trúc Dữ liệu" theo yêu cầu

# Hiển thị Kết quả
tk.Label(root, text="KẾT QUẢ:", font=('Arial', 10, 'bold')).grid(row=4, column=0, columnspan=2, pady=5, sticky='w')
tk.Label(root, textvariable=path_result, wraplength=350, justify=tk.LEFT, font=('Arial', 10)).grid(row=5, column=0, columnspan=2, padx=10, sticky='w')
tk.Label(root, textvariable=cost_result, font=('Arial', 10, 'italic')).grid(row=6, column=0, columnspan=2, padx=10, sticky='w')

# Khởi chạy giao diện
root.mainloop()
