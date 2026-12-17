"""Tk desktop UI. Tk objects are touched exclusively by the main thread."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import queue
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageFont, ImageTk

from .demo import ROOT, COLORS, Frame, write_json, save_input_list
from .web_demo import BrowserSession
from io import BytesIO

BG, CARD, INNER = '#0B111C', '#141F30', '#09111D'
FG, MUTED, ACCENT = '#ECF1F7', '#9AAFC5', '#44D9BC'


def pil_font(size=20):
    for path in ('C:/Windows/Fonts/malgunbd.ttf',
                 '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf',
                 '/usr/share/fonts/truetype/noto/NotoSansKR-Regular.ttf'):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def export_frame(frame, folder, names, mode):
    """Portable full-image export; preserve all predictions, not the UI filter."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    import hashlib
    stem = hashlib.sha256(frame.sample.sample_id.encode()).hexdigest()[:12]
    target = folder/(stem+'_result.png')
    image = frame.image.copy()
    draw = ImageDraw.Draw(image)
    font = pil_font(max(12, min(22, image.width//24)))
    occupied = []
    for pred in frame.predictions:
        color = COLORS[pred['class_id']]
        x1, y1, x2, y2 = pred['bbox_xyxy']
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = f"{names[pred['class_id']]} conf {pred['confidence']:.2f}"
        box = draw.textbbox((0, 0), label, font=font)
        tw, th = box[2]-box[0]+8, box[3]-box[1]+8
        lx = max(0, min(x1, image.width-tw))
        ly = max(0, y1-th)
        for _ in range(len(occupied)+2):
            candidate = (lx, ly, lx+tw, ly+th)
            if not any(candidate[0] < b[2] and candidate[2] > b[0] and candidate[1] < b[3] and candidate[3] > b[1] for b in occupied):
                break
            ly = min(image.height-th, ly+th+2)
        occupied.append((lx, ly, lx+tw, ly+th))
        draw.rectangle(occupied[-1], fill=color)
        draw.text((lx+4, ly+4-box[1]), label, font=font, fill=BG)
    image.save(target)
    frame.image.save(folder/(stem+'_original.png'))
    write_json(folder/(stem+'.json'), {'sample_id': frame.sample.sample_id, 'image': frame.sample.image,
               'mode': mode, 'predictions': frame.predictions, 'model_forward_ms': frame.model_forward_ms,
               'pipeline_ms': frame.pipeline_ms})
    return target


class ImageView(tk.Canvas):
    def __init__(self, parent, app, result=False, roi=False):
        super().__init__(parent, bg=INNER, highlightthickness=0, width=320, height=220)
        self.app, self.result, self.roi = app, result, roi
        self.photo = None
        self.transform = None
        self.drag = None
        self.bind('<Configure>', lambda event: app.defer_render())
        if not roi:
            self.bind('<MouseWheel>', self.wheel)
            self.bind('<Button-4>', lambda e: self.zoom_at(e, 1.2))
            self.bind('<Button-5>', lambda e: self.zoom_at(e, 1/1.2))
            self.bind('<ButtonPress-1>', self.press)
            self.bind('<B1-Motion>', self.move)
            self.bind('<ButtonRelease-1>', self.release)
            self.bind('<Double-Button-1>', lambda event: app.fit_view())

    def wheel(self, event):
        self.zoom_at(event, 1.2 if event.delta > 0 else 1/1.2)

    def zoom_at(self, event, factor):
        if not self.transform:
            return
        scale, ox, oy = self.transform
        image = self.app.display_image()
        if image is None:
            return
        px, py = (event.x-ox)/scale, (event.y-oy)/scale
        old = self.app.zoom
        self.app.zoom = max(1., min(8., old*factor))
        new_scale = scale*self.app.zoom/old
        self.app.center = ((px-(event.x-self.winfo_width()/2)/new_scale)/image.width,
                           (py-(event.y-self.winfo_height()/2)/new_scale)/image.height)
        self.app.clamp_center()
        self.app.render()

    def press(self, event):
        self.drag = (event.x, event.y, self.app.center)

    def move(self, event):
        if not self.drag or not self.transform:
            return
        image = self.app.display_image()
        scale = self.transform[0]
        x, y, center = self.drag
        self.app.center = (center[0]-(event.x-x)/scale/image.width,
                           center[1]-(event.y-y)/scale/image.height)
        self.app.clamp_center()
        self.app.render()

    def release(self, event):
        if self.drag and abs(event.x-self.drag[0])+abs(event.y-self.drag[1]) < 6 and self.result:
            if self.transform and self.app.frame:
                scale, ox, oy = self.transform
                x, y = (event.x-ox)/scale, (event.y-oy)/scale
                candidates = []
                for i, pred in self.app.visible_predictions():
                    x1, y1, x2, y2 = pred['bbox_xyxy']
                    margin = 7/scale
                    if x1-margin <= x <= x2+margin and y1-margin <= y <= y2+margin:
                        candidates.append(((x2-x1)*(y2-y1), i))
                if candidates:
                    self.app.select(min(candidates)[1])
        self.drag = None

    def show(self, image, predictions=(), center=(.5, .5), zoom=1., selected=None, boxes=True):
        self.delete('all')
        width, height = max(2, self.winfo_width()), max(2, self.winfo_height())
        if image is None:
            self.transform = None
            self.create_text(width/2, height/2, text='이미지를 준비하세요', fill=MUTED, font=(self.app.font, 16))
            return
        scale = min(width/image.width, height/image.height)*zoom
        ox, oy = width/2-center[0]*image.width*scale, height/2-center[1]*image.height*scale
        self.transform = scale, ox, oy
        viewport = image.transform((width, height), Image.Transform.AFFINE,
                    (1/scale, 0, -ox/scale, 0, 1/scale, -oy/scale),
                    Image.Resampling.BILINEAR, fillcolor=INNER)
        self.photo = ImageTk.PhotoImage(viewport)
        self.create_image(0, 0, image=self.photo, anchor='nw')
        if not boxes:
            return
        occupied = []
        for i, pred in predictions:
            x1, y1, x2, y2 = pred['bbox_xyxy']
            x1, x2, y1, y2 = ox+x1*scale, ox+x2*scale, oy+y1*scale, oy+y2*scale
            if x2 < 0 or y2 < 0 or x1 > width or y1 > height:
                continue
            color = COLORS[pred['class_id']]
            self.create_rectangle(x1, y1, x2, y2, outline=color, width=4 if i == selected else 2)
            if self.app.labels.get() and not self.roi:
                label = f"{self.app.names[pred['class_id']]} conf {pred['confidence']:.2f}"
                text = self.create_text(0, 0, text=label, anchor='nw', font=(self.app.font, 12, 'bold'), fill=BG)
                _, _, tw, th = self.bbox(text)
                tw, th = tw+10, th+5
                lx, ly = max(0, min(x1, width-tw)), max(0, y1-th-2)
                for _ in range(len(occupied)+2):
                    candidate = (lx, ly, lx+tw, ly+th)
                    if not any(candidate[0] < b[2] and candidate[2] > b[0] and candidate[1] < b[3] and candidate[3] > b[1] for b in occupied):
                        break
                    ly = min(height-th, ly+th+3)
                occupied.append((lx, ly, lx+tw, ly+th))
                background = self.create_rectangle(*occupied[-1], fill=color, outline='')
                self.coords(text, lx+5, ly+2)
                self.tag_raise(text, background)


class DemoApp:
    """Desktop view over the same inspection controller as the browser."""
    def __init__(self, root, args, project_root=ROOT, output_base=None):
        self.root, self.args = root, args
        self.project_root = Path(project_root)
        self.session = BrowserSession(args, project_root, output_base)
        self.names = {int(k): v for k, v in self.session.names.items()}
        self.font = 'Malgun Gothic' if sys.platform == 'win32' else 'NanumGothic'
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='inspection-images')
        self.events = queue.Queue()
        self.busy, self.closing = False, False
        self.pending_jobs = 0
        self.input_jobs = 0
        self.frame = self.preview = None
        self.selected = self.focus = None
        self.zoom, self.center = 1., (.5, .5)
        self.render_id, self.image_key = None, None
        self.notice = ''
        self.state = self.session.state()
        self.device = tk.StringVar(value=args.device)
        self.conf, self.nms, self.imgsz = tk.StringVar(value=str(self.session.config.conf)), tk.StringVar(value='.5'), tk.StringVar(value='512')
        self.boxes, self.labels, self.roi_boxes = tk.BooleanVar(value=True), tk.BooleanVar(value=True), tk.BooleanVar(value=True)
        self.mode_text = tk.StringVar()
        self.device_text = tk.StringVar(value='NVIDIA Jetson')
        self.status, self.chapter, self.caption = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.file_text, self.count_text, self.progress_text = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.timing, self.roi_text = tk.StringVar(), tk.StringVar(value='선택 영역 확대')
        self.jump = tk.StringVar(value='1')
        self.stats = [tk.StringVar(value='—') for _ in range(4)]
        self._build()
        self.root.after(50, self._poll)

    def label(self, parent, text='', size=12, color=FG, bold=False, variable=None):
        return tk.Label(parent, text=text, textvariable=variable, bg=parent.cget('bg'), fg=color,
                        font=(self.font, size, 'bold' if bold else 'normal'), anchor='w')

    def button(self, parent, title, action, primary=False):
        return tk.Button(parent, text=title, command=action, bg=ACCENT if primary else '#23344B',
                         fg=BG if primary else FG, relief='flat', borderwidth=0, padx=12, pady=7,
                         activebackground='#426481', activeforeground=FG, font=(self.font, 10, 'bold'))

    def _build(self):
        root = self.root
        root.title('MOVEMENTS · 관로 분석')
        root.configure(bg=BG)
        root.geometry(f'{min(1820,root.winfo_screenwidth()-60)}x{min(1000,root.winfo_screenheight()-80)}+20+20')
        root.minsize(1120, 720)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.attributes('-fullscreen', self.args.fullscreen)
        root.bind('<F11>', lambda e: self.fullscreen())
        root.bind('<Escape>', lambda e: root.attributes('-fullscreen', False))
        root.bind('<F8>', lambda e: self.toggle_settings())
        root.bind('<space>', lambda e: self.shortcut(self.play_pause))
        root.bind('<Left>', lambda e: self.shortcut(lambda: self.action('previous')))
        root.bind('<Right>', lambda e: self.shortcut(lambda: self.action('next')))
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('Treeview', background=CARD, fieldbackground=CARD, foreground=FG,
                        rowheight=34, font=(self.font, 12), borderwidth=0)
        style.configure('Treeview.Heading', background='#23344B', foreground=FG, font=(self.font, 11, 'bold'))
        style.map('Treeview', background=[('selected', '#36577C')])
        style.configure('Horizontal.TProgressbar', troughcolor='#23344B', background=ACCENT)
        head = tk.Frame(root, bg=CARD, padx=18, pady=12)
        head.pack(fill='x')
        self.label(head, 'MOVEMENTS', 23, bold=True).pack(side='left')
        self.label(head, '관로 분석 · M3', 13, MUTED).pack(side='left', padx=20)
        self.label(head, size=12, color=ACCENT, variable=self.mode_text).pack(side='left')
        self.button(head, '전체 화면', self.fullscreen).pack(side='right', padx=4)
        self.button(head, '작업 설정 F8', self.toggle_settings).pack(side='right', padx=4)
        self.label(head, size=11, color=MUTED, variable=self.device_text).pack(side='right', padx=12)
        self.toolbar = tk.Frame(root, bg=CARD, padx=12, pady=8)
        self.toolbar.pack(fill='x', pady=(5,0))
        row = tk.Frame(self.toolbar, bg=CARD)
        row.pack(fill='x')
        for name, command in [('이미지 폴더', self.choose_folder), ('입력 목록 열기', self.choose_inputs),
                              ('저장 결과 열기', self.choose_results), ('기본 데이터', self.default_inputs),
                              ('입력 목록 저장', self.save_inputs)]:
            self.button(row, name, command).pack(side='left', padx=3)
        settings = tk.Frame(self.toolbar, bg=CARD)
        settings.pack(fill='x', pady=(8,0))
        self.setting_widgets = []
        for title, var in [('실행 장치', self.device), ('Confidence 문턱', self.conf), ('NMS IoU', self.nms), ('입력 크기', self.imgsz)]:
            self.label(settings, title, 10, MUTED).pack(side='left', padx=(8,5))
            widget = tk.Entry(settings, textvariable=var, width=7, bg=INNER, fg=FG, insertbackground=FG,
                              disabledbackground=INNER, disabledforeground=MUTED, relief='flat', font=(self.font,11))
            widget.pack(side='left', ipady=5)
            self.setting_widgets.append(widget)
        summary = tk.Frame(root, bg=BG)
        self.summary_bar = summary
        summary.pack(fill='x', padx=16, pady=8)
        for i, name in enumerate(('입력 이미지', '분석 완료 / 조회 가능', '누적 검출', '작업 경과')):
            card = tk.Frame(summary, bg=CARD, padx=14, pady=7)
            card.pack(side='left', fill='x', expand=True, padx=4)
            self.label(card, name, 10, MUTED).pack(fill='x')
            self.label(card, size=17, bold=True, variable=self.stats[i]).pack(fill='x')
        title = tk.Frame(root, bg=BG, padx=20)
        title.pack(fill='x', pady=(0,7))
        self.label(title, size=14, bold=True, variable=self.chapter).pack(side='left')
        self.label(title, size=10, color=MUTED, variable=self.caption).pack(side='right')
        self.body = tk.Frame(root, bg=BG)
        self.body.pack(fill='both', expand=True, padx=12)
        self.body.grid_propagate(False)
        self.body.rowconfigure(0, weight=1)
        for col, weight in ((0,3),(1,3),(2,2)):
            self.body.columnconfigure(col, weight=weight, uniform='views')
        self.views=[]
        for col, name in ((0,'원본 이미지'),(1,'검출 결과')):
            panel=tk.Frame(self.body,bg=CARD,padx=10,pady=8)
            panel.grid(row=0,column=col,sticky='nsew',padx=5)
            self.label(panel,name,15,bold=True).pack(fill='x',pady=(0,6))
            view=ImageView(panel,self,result=col==1)
            view.pack(fill='both',expand=True)
            self.views.append(view)
        side=tk.Frame(self.body,bg=CARD,padx=12,pady=8)
        side.grid(row=0,column=2,sticky='nsew',padx=5)
        side.columnconfigure(0,weight=1)
        side.rowconfigure(1,weight=3,minsize=70)
        side.rowconfigure(5,weight=2,minsize=70)
        self.label(side,size=13,bold=True,variable=self.roi_text).grid(row=0,column=0,sticky='ew')
        self.roi=ImageView(side,self,result=True,roi=True)
        self.roi.grid(row=1,column=0,sticky='nsew',pady=7)
        tk.Checkbutton(side,text='확대 영역 박스',variable=self.roi_boxes,command=self.render,bg=CARD,fg=FG,
                       selectcolor=INNER,font=(self.font,10)).grid(row=2,column=0,sticky='w')
        chips=tk.Frame(side,bg=CARD)
        chips.grid(row=3,column=0,sticky='ew',pady=6)
        self.chips={}
        for cls in (None,0,1,2,3):
            button=self.button(chips,'전체' if cls is None else self.names[cls],lambda c=cls:self.set_focus(c))
            button.configure(padx=6)
            button.pack(side='left',fill='x',expand=True,padx=2)
            self.chips[cls]=button
        self.label(side,size=11,color=MUTED,variable=self.count_text).grid(row=4,column=0,sticky='ew',pady=3)
        table_frame=tk.Frame(side,bg=CARD)
        table_frame.grid(row=5,column=0,sticky='nsew')
        self.table=ttk.Treeview(table_frame,columns=('class','conf'),show='headings',height=4,selectmode='browse')
        self.table.heading('class',text='검출 클래스')
        self.table.heading('conf',text='검출 점수')
        self.table.column('class',width=145,stretch=True)
        self.table.column('conf',width=90,stretch=False,anchor='e')
        self.table.pack(side='left',fill='both',expand=True)
        scroll=ttk.Scrollbar(table_frame,orient='vertical',command=self.table.yview)
        scroll.pack(side='right',fill='y')
        self.table.configure(yscrollcommand=scroll.set)
        self.table.bind('<<TreeviewSelect>>',self.table_selected)
        timing=self.label(side,size=10,color=MUTED,variable=self.timing)
        timing.grid(row=6,column=0,sticky='ew',pady=(8,0))
        side.bind('<Configure>',lambda e:timing.configure(wraplength=max(160,e.width-30)))
        bottom=tk.Frame(root,bg=CARD,padx=14,pady=9)
        bottom.pack(fill='x',padx=16,pady=(8,0))
        info=tk.Frame(bottom,bg=CARD)
        info.pack(fill='x')
        self.label(info,size=10,color=MUTED,variable=self.file_text).pack(side='left')
        self.label(info,size=11,variable=self.progress_text).pack(side='right')
        self.progress=ttk.Progressbar(bottom,maximum=100)
        self.progress.pack(fill='x',pady=7)
        controls=tk.Frame(bottom,bg=CARD)
        controls.pack(fill='x')
        self.previous=self.button(controls,'이전 ←',lambda:self.action('previous'))
        self.previous.pack(side='left',padx=3)
        self.play_button=self.button(controls,'분석 시작',self.play_pause,True)
        self.play_button.pack(side='left',padx=3)
        self.next=self.button(controls,'다음 →',lambda:self.action('next'))
        self.next.pack(side='left',padx=3)
        self.stop_button=self.button(controls,'작업 정지',lambda:self.action('stop'))
        self.stop_button.pack(side='left',padx=3)
        self.button(controls,'최신 결과',lambda:self.action('follow')).pack(side='left',padx=3)
        tk.Entry(controls,textvariable=self.jump,width=5,bg=INNER,fg=FG,font=(self.font,11)).pack(side='left',padx=(10,3))
        self.button(controls,'번호 이동',self.review_number).pack(side='left')
        controls=tk.Frame(bottom,bg=CARD)
        controls.pack(fill='x',pady=(7,0))
        for name,var in (('박스',self.boxes),('클래스명',self.labels)):
            tk.Checkbutton(controls,text=name,variable=var,command=self.render,bg=CARD,fg=FG,selectcolor=INNER,
                           font=(self.font,10)).pack(side='left',padx=3)
        self.button(controls,'저장 폴더',self.open_output).pack(side='right',padx=3)
        self.button(controls,'결과 이미지 저장',self.save_current).pack(side='right',padx=3)
        self.button(controls,'화면 맞춤',self.fit_view).pack(side='right',padx=3)
        self.label(root,size=10,color=MUTED,variable=self.status).pack(fill='x',padx=20,pady=7)

    def shortcut(self, action):
        if not isinstance(self.root.focus_get(),(tk.Entry,tk.Spinbox)):
            action()
            return 'break'

    def fullscreen(self):
        self.root.attributes('-fullscreen',not self.root.attributes('-fullscreen'))

    def toggle_settings(self):
        if self.toolbar.winfo_manager(): self.toolbar.pack_forget()
        else: self.toolbar.pack(fill='x',pady=(5,0),before=self.summary_bar)

    def submit(self, kind, function, key=None):
        self.pending_jobs+=1
        self.busy=True
        future=self.executor.submit(function)
        def done(result):
            try:self.events.put((kind,key,result.result(),None))
            except Exception as error:self.events.put((kind,key,None,str(error)))
        future.add_done_callback(done)

    def configure(self, source, path=''):
        if self.session.active:return
        self.notice='입력 확인 중…'
        self.input_jobs+=1
        self.submit('configure',lambda:self.session.configure(source,path))

    def default_inputs(self): self.configure('manifest')

    def choose_folder(self):
        if self.session.active:return
        path=filedialog.askdirectory(title='분석할 이미지 폴더 (하위 폴더 포함)')
        if path:self.configure('folder',path)

    def choose_inputs(self):
        if self.session.active:return
        path=filedialog.askopenfilename(title='입력 목록 JSON/JSONL',filetypes=[('입력 목록','*.json *.jsonl')])
        if path:self.configure('input_list',path)

    def choose_results(self):
        if self.session.active:return
        path=filedialog.askopenfilename(title='저장된 predictions.jsonl',filetypes=[('분석 결과','*.jsonl')])
        if path:self.configure('replay',path)

    def save_inputs(self):
        path=filedialog.asksaveasfilename(title='입력 목록 저장',defaultextension='.json',initialfile='input_list.json')
        if path:save_input_list(path,self.session.input_samples(),self.project_root)

    def start_job(self, force_live=True):
        if self.input_jobs:
            self.notice='입력 확인이 끝난 뒤 분석을 시작하세요.'
            return
        try:
            self.session.start({'device':self.device.get().strip(),'conf':float(self.conf.get()),
                                'nms_iou':float(self.nms.get()),'imgsz':int(self.imgsz.get()),'force_live':force_live})
            self.frame=self.preview=None
            self.image_key=None
            self.notice=''
            self.render()
        except (ValueError,TypeError) as error:messagebox.showerror('작업 설정 확인',str(error))

    def play_pause(self):
        if self.session.active:self.action('pause')
        else:self.start_job()

    def action(self, name, index=None):
        try:self.session.action(name,index);self.notice=''
        except ValueError as error:self.notice=str(error)

    def review_number(self):
        try:self.action('review',int(self.jump.get())-1)
        except ValueError:self.notice='조회할 이미지 번호를 입력하세요.'

    def _poll(self):
        try:
            while True:
                kind,key,value,error=self.events.get_nowait()
                self.pending_jobs-=1
                self.busy=self.pending_jobs>0
                if kind=='configure':self.input_jobs-=1
                if error:
                    self.notice=error
                elif kind=='image' and key[0]==self.session.run_id:
                    image,snapshot=value
                    if not snapshot['frame'] and snapshot['index'] in self.session.history:
                        self.image_key=None
                        continue
                    if snapshot['frame']:
                        row=snapshot['frame']
                        self.frame=Frame(self.session.samples[snapshot['index']],image,row['predictions'],row['model_forward_ms'],row['pipeline_ms'])
                        self.preview=None
                    else:self.frame,self.preview=None,image
                    self.display_index=snapshot['index']
                    self.display_name=snapshot['filename']
                    self.zoom,self.center=1.,(.5,.5)
                    self.selected=None
                    self.rebuild_table()
                    self.render()
                elif kind=='configure':
                    self.frame=self.preview=None
                    self.image_key=None
                    self.notice=''
                    self.rebuild_table()
                    self.render()
                elif kind=='save':self.notice='결과 이미지 저장: '+str(value)
        except queue.Empty:pass
        s=self.session.state()
        self.state=s
        if not s['displayable'] and self.display_image() is not None:
            self.frame=self.preview=None
            self.rebuild_table()
            self.render()
        self.mode_text.set('저장 결과 조회' if s['mode']=='replay' else '원본 · 무작위 분석')
        self.device_text.set('NVIDIA Jetson')
        self.chapter.set('일시정지' if s['paused'] else s['title'])
        self.caption.set('결과 / 원본 조회 중 · 분석 순서 유지' if not s['follow_latest'] and s['active'] else s['caption'])
        elapsed=s['elapsed_seconds']
        clock='—' if elapsed is None else f'{int(elapsed)//3600:02d}:{int(elapsed)//60%60:02d}:{int(elapsed)%60:02d}'
        for var,value in zip(self.stats,(f"{s['total']:,}장",f"{s['processed']:,} / {s['total']:,}",f"{s['total_detections']:,}개",clock)):var.set(value)
        self.progress['value']=100*s['processed']/s['total']
        display_index=getattr(self,'display_index',s['index'])
        self.progress_text.set(f"분석 {s['processed']}/{s['total']} · 표시 {s['displayed_images']}장 · 검출 0개 제외 {s['empty_images']}장")
        self.file_text.set(getattr(self,'display_name',s['filename']) if s['displayable'] else '검출 결과가 있는 이미지를 기다리는 중')
        self.status.set(s['error'] or self.notice or ('저장: '+s['output'] if s['output'] else '입력: '+s['source']))
        self.play_button.configure(text=('분석 재개' if s['paused'] else '일시정지') if s['active'] else ('다시 분석' if s['mode']=='replay' or s['processed'] else '분석 시작'),state='disabled' if s['phase']=='preparing' or self.input_jobs else 'normal')
        self.previous.configure(state='normal' if s['can_previous'] else 'disabled')
        self.next.configure(state='normal' if s['can_next'] else 'disabled')
        self.stop_button.configure(state='normal' if s['active'] else 'disabled')
        for widget in self.setting_widgets:widget.configure(state='disabled' if s['active'] else 'normal')
        key=(s['run_id'],s['index'],s['revision'])
        if not self.closing and not self.busy and s['displayable'] and key!=self.image_key:
            self.image_key=key
            def load(snapshot=s):
                data=self.session.image(snapshot['run_id'],snapshot['index'])
                with Image.open(BytesIO(data)) as image:return image.convert('RGB'),snapshot
            self.submit('image',load,key)
        if self.closing and not self.session.active and not self.busy:
            self.executor.shutdown(wait=False)
            self.root.destroy()
            return
        self.root.after(100,self._poll)

    def visible_predictions(self):
        return [(i,p) for i,p in enumerate(self.frame.predictions) if self.focus is None or p['class_id']==self.focus] if self.frame else []

    def rebuild_table(self):
        self.table.delete(*self.table.get_children())
        visible=self.visible_predictions()
        for i,p in visible:
            self.table.tag_configure(str(p['class_id']),foreground=COLORS[p['class_id']])
            self.table.insert('','end',iid=str(i),values=(self.names[p['class_id']],f"{p['confidence']:.3f}"),tags=(str(p['class_id']),))
        if self.selected not in [i for i,p in visible]:self.selected=visible[0][0] if visible else None
        if self.selected is not None:self.table.selection_set(str(self.selected))
        self.count_text.set(f'전체 {len(self.frame.predictions)}개 · 표시 {len(visible)}개' if self.frame else '분석 대기')
        self.timing.set(f'파이프라인 {self.frame.pipeline_ms:.1f} ms · 모델 {self.frame.model_forward_ms:.1f} ms' if self.frame and self.frame.pipeline_ms is not None else '검출 점수는 개별 박스의 모델 출력값입니다.')

    def set_focus(self, cls):self.focus=cls;self.rebuild_table();self.render()
    def table_selected(self,event=None):
        rows=self.table.selection()
        if rows and int(rows[0])!=self.selected:self.select(int(rows[0]))
    def select(self,index):
        self.selected=index
        if self.table.exists(str(index)):self.table.selection_set(str(index));self.table.see(str(index))
        self.render()
    def display_image(self):return self.frame.image if self.frame else self.preview
    def clamp_center(self):self.center=tuple(max(0.,min(1.,v)) for v in self.center)
    def fit_view(self):self.zoom,self.center=1.,(.5,.5);self.render()
    def defer_render(self):
        if self.render_id:self.root.after_cancel(self.render_id)
        self.render_id=self.root.after(50,self.render)
    def render(self):
        self.render_id=None
        image=self.display_image()
        for cls,button in self.chips.items():button.configure(bg=ACCENT if cls==self.focus else '#23344B',fg=BG if cls==self.focus else FG)
        self.views[0].show(image,center=self.center,zoom=self.zoom,boxes=False)
        self.views[1].show(image if self.frame else None,self.visible_predictions(),self.center,self.zoom,self.selected,self.boxes.get())
        if self.frame and self.selected is not None:
            pred=self.frame.predictions[self.selected]
            x1,y1,x2,y2=pred['bbox_xyxy']
            span=max(x2-x1,y2-y1,20)*3.5
            fit=min(max(2,self.roi.winfo_width())/image.width,max(2,self.roi.winfo_height())/image.height)
            zoom=min(max(2,self.roi.winfo_width()),max(2,self.roi.winfo_height()))/span/fit
            self.roi.show(image,[(self.selected,pred)],((x1+x2)/2/image.width,(y1+y2)/2/image.height),zoom,self.selected,self.roi_boxes.get())
            self.roi_text.set(f"선택 확대 · {self.names[pred['class_id']]} · {pred['confidence']:.3f}")
        else:self.roi.show(None);self.roi_text.set('선택 영역 확대')
    def save_current(self):
        if self.frame and not self.busy:
            frame=self.frame
            folder=Path(self.session.output)/'images' if self.session.output else self.project_root/'outputs/inspection_images'
            self.submit('save',lambda:export_frame(frame,folder,self.names,self.session.mode))
    def open_output(self):
        if not self.session.output:return
        if sys.platform=='win32':os.startfile(self.session.output)
        else:subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',self.session.output])
    def close(self):
        self.closing=True
        with self.session.condition:
            self.session.closed=self.session.stopping=True
            self.session.condition.notify_all()
