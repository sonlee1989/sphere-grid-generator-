"""
空间网格纯杆件生成、评估与PDF报告系统 v1.1 
"""

import numpy as np
import tkinter as tk
from tkinter import messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pyvista as pv
import ezdxf
import os

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader

def setup_chinese_fonts():
    matplotlib_font_path = None
    font_paths = [
        'C:/Windows/Fonts/simhei.ttf',
        '/System/Library/Fonts/PingFang.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
    ]
    for font_path in font_paths:
        if os.path.exists(font_path):
            matplotlib_font_path = font_path
            font_prop = font_manager.FontProperties(fname=font_path)
            plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
            plt.rcParams['axes.unicode_minus'] = False
            break
    if not matplotlib_font_path:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        
    reportlab_font_name = 'ChineseFont'
    if matplotlib_font_path:
        try:
            pdfmetrics.registerFont(TTFont(reportlab_font_name, matplotlib_font_path))
            return reportlab_font_name
        except: pass
    try:
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
        return 'STSong-Light'
    except: return 'Helvetica'

RL_FONT_NAME = setup_chinese_fonts()

class SphereFrameGenerator:
    def __init__(self):
        self.vertices = []
        self.faces = []
        self.vertex_cache = {}
    
    def normalize_to_sphere(self, point, radius=1.0):
        point_array = np.array(point)
        norm = np.linalg.norm(point_array)
        if norm > 0:
            return (point_array / norm * radius).tolist()
        return point
    
    def get_or_create_vertex(self, point):
        key = tuple(round(coord, 8) for coord in point)
        if key in self.vertex_cache:
            return self.vertex_cache[key]
        self.vertices.append(point)
        idx = len(self.vertices) - 1
        self.vertex_cache[key] = idx
        return idx
    
    def generate_geodesic_sphere(self, diameter, target_length, cut_ratio=1.0):
        radius = diameter / 2.0
        z_cut = radius * (2 * cut_ratio - 1)
        
        self.vertices = []
        self.faces = []
        self.vertex_cache = {}
        
        t = (1.0 + np.sqrt(5.0)) / 2.0
        base_points = [
            [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
            [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
            [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]
        ]
        base_vertices = [self.normalize_to_sphere(p, radius) for p in base_points]
        base_indices = [self.get_or_create_vertex(v) for v in base_vertices]
        
        base_faces = [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]
        ]
        self.faces = base_faces
        
        initial_edge = radius * 4.0 / np.sqrt(10.0 + 2.0 * np.sqrt(5.0))
        subdivisions = 0
        while initial_edge > target_length:
            initial_edge /= 2.0
            subdivisions += 1
        subdivisions = max(1, subdivisions)
        
        for _ in range(subdivisions):
            new_faces = []
            edge_mid_cache = {}
            for tri in self.faces:
                v0, v1, v2 = tri
                def get_mid(a, b):
                    key = tuple(sorted([a, b]))
                    if key in edge_mid_cache:
                        return edge_mid_cache[key]
                    point_a = np.array(self.vertices[a])
                    point_b = np.array(self.vertices[b])
                    mid_point = (point_a + point_b) / 2.0
                    mid_sphere = self.normalize_to_sphere(mid_point, radius)
                    mid_idx = self.get_or_create_vertex(mid_sphere)
                    edge_mid_cache[key] = mid_idx
                    return mid_idx
                
                a = get_mid(v0, v1)
                b = get_mid(v1, v2)
                c = get_mid(v2, v0)
                new_faces.append([v0, a, c])
                new_faces.append([a, v1, b])
                new_faces.append([c, b, v2])
                new_faces.append([a, b, c])
            self.faces = new_faces
            
        edges = set()
        for tri in self.faces:
            edges.add(tuple(sorted([tri[0], tri[1]])))
            edges.add(tuple(sorted([tri[1], tri[2]])))
            edges.add(tuple(sorted([tri[2], tri[0]])))
            
        # 5. 应用水平切削
        if cut_ratio < 1.0:
            valid_edges = set()
            for edge in edges:
                # 严格检查索引范围防止越界
                if edge[0] < len(self.vertices) and edge[1] < len(self.vertices):
                    if self.vertices[edge[0]][2] <= z_cut and self.vertices[edge[1]][2] <= z_cut:
                        valid_edges.add(edge)
            edges = valid_edges
            
            # 【核心修复】执行严格的节点重映射，避免索引越界
            used_vertices = set()
            for edge in edges:
                used_vertices.update(edge)
                
            old_to_new = {}
            new_vertices = []
            for i, vertex in enumerate(self.vertices):
                if i in used_vertices:
                    old_to_new[i] = len(new_vertices)
                    new_vertices.append(vertex)
                    
            new_edges = set()
            for edge in edges:
                new_edges.add(tuple(sorted([old_to_new[edge[0]], old_to_new[edge[1]]])))
                
            self.vertices = new_vertices
            edges = new_edges
            
        return np.array(self.vertices), list(edges)

class FrameEvaluator:
    @staticmethod
    def evaluate(vertices, edges):
        vertices = np.array(vertices)
        lengths = []
        degrees = np.zeros(len(vertices), dtype=int)
        for edge in edges:
            p1, p2 = vertices[edge[0]], vertices[edge[1]]
            lengths.append(np.linalg.norm(p1 - p2))
            degrees[edge[0]] += 1
            degrees[edge[1]] += 1
        lengths = np.array(lengths)
        stats = {
            "节点数": len(vertices), "杆件数": len(edges),
            "平均杆长": np.mean(lengths) if len(lengths)>0 else 0,
            "杆长标准差": np.std(lengths) if len(lengths)>0 else 0,
            "杆长变异系数": (np.std(lengths) / np.mean(lengths)) if np.mean(lengths) > 0 else 0,
            "最大节点度数": np.max(degrees) if len(degrees)>0 else 0,
            "度数分布": dict(zip(*np.unique(degrees, return_counts=True))) if len(degrees)>0 else {}
        }
        return stats, lengths, degrees
    
    @staticmethod
    def generate_report_figures(vertices, edges, stats, lengths, degrees):
        vertices = np.array(vertices)
        fig = plt.figure(figsize=(16, 12), dpi=150)
        fig.suptitle('空间网格杆系评估报告', fontsize=20, fontweight='bold')
        ax1 = fig.add_subplot(231, projection='3d')
        for edge in edges:
            p1, p2 = vertices[edge[0]], vertices[edge[1]]
            ax1.plot3D([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], 'c-', linewidth=1.2)
        ax1.set_title('三维整体图')
        ax5 = fig.add_subplot(235)
        if len(lengths) > 0:
            ax5.hist(lengths, bins=30, color='steelblue', edgecolor='black')
            ax5.axvline(stats["平均杆长"], color='red', linestyle='--')
        ax5.set_title('杆长分布直方图')
        plt.tight_layout()
        img_path = "temp_evaluation_plot.png"
        plt.savefig(img_path, dpi=300, bbox_inches='tight')
        plt.close()
        return img_path

class PDFExporter:
    @staticmethod
    def export(stats, img_path, filename=None):
        if filename is None:
            filename = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF files", "*.pdf")])
            if not filename: return None
        try:
            c = canvas.Canvas(filename, pagesize=A4)
            width, height = A4
            c.setFont(RL_FONT_NAME, 24)
            c.drawCentredString(width / 2, height - 50, "空间网格杆系评估报告")
            c.setFont(RL_FONT_NAME, 12)
            text_y = height - 80
            for key, val in stats.items():
                if key != "度数分布":
                    val_str = f"{val:.4f}" if isinstance(val, float) else f"{val}"
                    c.drawString(50, text_y, f"{key}: {val_str}")
                    text_y -= 20
            if os.path.exists(img_path):
                img = ImageReader(img_path)
                iw, ih = img.getSize()
                ratio = min((width - 60) / iw, (height - 250) / ih)
                c.drawImage(img, (width - iw*ratio)/2, 20, width=iw*ratio, height=ih*ratio, preserveAspectRatio=True)
            c.showPage(); c.save()
            if os.path.exists(img_path): os.remove(img_path)
            return filename
        except Exception as e:
            messagebox.showerror("导出错误", str(e)); return None

class DXFExporter:
    @staticmethod
    def export_frame(vertices, edges, filename=None):
        if filename is None:
            filename = filedialog.asksaveasfilename(defaultextension=".dxf", filetypes=[("DXF files", "*.dxf")])
            if not filename: return None
        try:
            doc = ezdxf.new('R2010'); msp = doc.modelspace()
            for edge in edges:
                msp.add_line(vertices[edge[0]].tolist(), vertices[edge[1]].tolist())
            doc.saveas(filename); return filename
        except Exception as e:
            messagebox.showerror("导出错误", str(e)); return None

class SpaceGridApp:
    def __init__(self, root):
        self.root = root
        self.root.title("空间纯杆系生成与评估系统 v1.1")
        self.root.geometry("500x450"); self.root.configure(bg='black')
        self.vertices = None; self.edges = None
        self.create_gui()
    
    def create_gui(self):
        main_frame = tk.Frame(self.root, bg='black'); main_frame.pack(fill='both', expand=True, padx=20, pady=20)
        tk.Label(main_frame, text="纯净球面杆系生成与评估", font=('SimHei', 16, 'bold'), fg='lime', bg='black').pack(pady=(0, 15))
        param_frame = tk.LabelFrame(main_frame, text="参数设置", font=('SimHei', 12), fg='white', bg='black')
        param_frame.pack(fill='x', pady=(0, 10))
        tk.Label(param_frame, text="球体直径:", fg='white', bg='black').grid(row=0, column=0, sticky='e', padx=5, pady=5)
        self.diameter_var = tk.StringVar(value="10.0")
        tk.Entry(param_frame, textvariable=self.diameter_var, bg='#333', fg='lime').grid(row=0, column=1, padx=5, pady=5)
        tk.Label(param_frame, text="目标杆长:", fg='white', bg='black').grid(row=1, column=0, sticky='e', padx=5, pady=5)
        self.length_var = tk.StringVar(value="1.5")
        tk.Entry(param_frame, textvariable=self.length_var, bg='#333', fg='lime').grid(row=1, column=1, padx=5, pady=5)
        tk.Label(param_frame, text="切削高度比:", fg='white', bg='black').grid(row=2, column=0, sticky='e', padx=5, pady=5)
        self.cut_var = tk.StringVar(value="1.0")
        tk.Entry(param_frame, textvariable=self.cut_var, bg='#333', fg='lime').grid(row=2, column=1, padx=5, pady=5)
        
        button_frame = tk.Frame(main_frame, bg='black'); button_frame.pack(fill='x', pady=15)
        tk.Button(button_frame, text="生成与评估", command=self.generate_and_evaluate, bg='lime', fg='black', width=12, height=2).pack(side='left', padx=5)
        tk.Button(button_frame, text="导出DXF", command=self.export_dxf, bg='orange', fg='black', width=12, height=2).pack(side='left', padx=5)
        tk.Button(button_frame, text="导出PDF报告", command=self.export_pdf, bg='#FF6666', fg='black', width=12, height=2).pack(side='left', padx=5)
        self.status_var = tk.StringVar(value="就绪")
        tk.Label(main_frame, textvariable=self.status_var, fg='white', bg='#222').pack(fill='x', pady=(10, 0))
    
    def generate_and_evaluate(self):
        try:
            diameter = float(self.diameter_var.get()); target_length = float(self.length_var.get()); cut_ratio = float(self.cut_var.get())
            generator = SphereFrameGenerator()
            self.vertices, self.edges = generator.generate_geodesic_sphere(diameter, target_length, cut_ratio)
            self.stats, self.lengths, self.degrees = FrameEvaluator.evaluate(self.vertices, self.edges)
            
            vertices_array = np.array(self.vertices)
            lines_for_pyvista = np.empty((len(self.edges), 3), dtype=np.int64)
            lines_for_pyvista[:, 0] = 2; lines_for_pyvista[:, 1:] = np.array(self.edges)
            mesh = pv.PolyData(vertices_array, lines=lines_for_pyvista.ravel())
            plotter = pv.Plotter(window_size=[1000, 700])
            plotter.add_mesh(mesh, style='wireframe', color='cyan', line_width=3)
            plotter.add_mesh(mesh, style='points', point_size=8, render_points_as_spheres=True, scalars=self.degrees, cmap='coolwarm')
            plotter.add_title("杆系结构 (按节点度数着色)", color='lime')
            plotter.show()
            self.status_var.set(f"生成完成 - 节点数:{self.stats['节点数']} | 杆件数:{self.stats['杆件数']}")
        except Exception as e:
            messagebox.showerror("错误", str(e))
            
    def export_dxf(self):
        if self.vertices is None: messagebox.showwarning("警告", "请先生成杆系"); return
        filename = DXFExporter.export_frame(self.vertices, self.edges)
        if filename: self.status_var.set(f"DXF导出成功: {os.path.basename(filename)}")
    
    def export_pdf(self):
        if self.vertices is None: messagebox.showwarning("警告", "请先生成杆系"); return
        try:
            img_path = FrameEvaluator.generate_report_figures(self.vertices, self.edges, self.stats, self.lengths, self.degrees)
            filename = PDFExporter.export(self.stats, img_path)
            if filename: self.status_var.set(f"PDF报告已导出: {os.path.basename(filename)}")
        except Exception as e:
            messagebox.showerror("错误", str(e))

if __name__ == "__main__":
    root = tk.Tk()
    app = SpaceGridApp(root)
    root.mainloop()
