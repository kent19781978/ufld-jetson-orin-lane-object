import cv2
import numpy as np
import pycuda.driver as cuda
# import pycuda.autoinit # We are managing context manually
import tensorrt as trt
import scipy.special
import time
import pandas as pd
import matplotlib.pyplot as plt
import traceback 
import os

# Matplotlib will use its default English fonts.
# No special font configuration for Chinese is included.

# Global constants
IMG_WIDTH = 800
IMG_HEIGHT = 288
lane_colors = [(0,0,255), (0,255,0), (255,0,0), (0,255,255)] # B, G, R, Cyan
culane_row_anchor = [121,131,141,150,160,170,180,189,199,209,219,228,238,248,258,267,277,287]

# Global variables for lane departure logic (set by draw_lanes)
lane_offset_start_time = None
lane_offset_duration = 0
lane_departure_active = False 
current_lane_boundaries = None

class ModelConfig():
    def __init__(self, img_w, img_h, row_anchor, griding_num, cls_num_per_lane):
        self.img_w, self.img_h = img_w, img_h
        self.row_anchor, self.griding_num, self.cls_num_per_lane = row_anchor, griding_num, cls_num_per_lane

class TensorRTLaneDetector:
    def __init__(self, engine_path, model_type='CULANE'):
        self.device = cuda.Device(0); self.ctx = self.device.make_context(); self.ctx.push()
        print("TensorRTLaneDetector: CUDA Context pushed.")
        self.TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.runtime = trt.Runtime(self.TRT_LOGGER)
            self.engine  = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        if model_type == 'CULANE': self.cfg = ModelConfig(1640,590,culane_row_anchor,200,18)
        else: raise ValueError("Unknown model type")
        self.num_buf = 2
        self.h_inputs = [cuda.pagelocked_empty((1,3,IMG_HEIGHT,IMG_WIDTH),np.float32,mem_flags=cuda.host_alloc_flags.PORTABLE) for _ in range(self.num_buf)]
        self.d_inputs = [cuda.mem_alloc(buf.nbytes) for buf in self.h_inputs]
        try: output_tensor_name = self.engine[self.engine.num_bindings-1]; output_shape = self.engine.get_tensor_shape(output_tensor_name)
        except Exception as e: print(f"Warning: Using get_binding_shape(1) due to: {e}"); output_shape = self.engine.get_binding_shape(1)
        self.h_output = np.empty(output_shape,dtype=np.float32); self.d_output = cuda.mem_alloc(self.h_output.nbytes)
        self.stream_h2d=cuda.Stream(); self.stream_trt=cuda.Stream()
        self.next_buf=0; self.first_run = True
        print("✅ TensorRT engine and GPU buffers ready.")

    def preprocess_to_host(self, frame, host_buffer):
        mat_gpu=cv2.cuda_GpuMat(); mat_gpu.upload(frame)
        mat_resized=cv2.cuda.resize(mat_gpu,(IMG_WIDTH,IMG_HEIGHT)); mat_rgb=cv2.cuda.cvtColor(mat_resized,cv2.COLOR_BGR2RGB)
        host_rgb=mat_rgb.download(); img=host_rgb.astype(np.float32)/255.0
        mean=np.array([0.485,0.456,0.406],dtype=np.float32); std=np.array([0.229,0.224,0.225],dtype=np.float32)
        img=(img-mean)/std; chw=np.transpose(img,(2,0,1)); host_buffer[0]=chw

    def detect(self, frame):
        buf_idx,prev_idx=self.next_buf,1-self.next_buf
        self.preprocess_to_host(frame,self.h_inputs[buf_idx])
        cuda.memcpy_htod_async(self.d_inputs[buf_idx],self.h_inputs[buf_idx],self.stream_h2d)
        result=None
        if not self.first_run:
            bindings=[int(self.d_inputs[prev_idx]),int(self.d_output)]
            self.context.execute_async_v2(bindings=bindings,stream_handle=self.stream_trt.handle)
            cuda.memcpy_dtoh_async(self.h_output,self.d_output,self.stream_trt)
            self.stream_trt.synchronize(); result=self.h_output.copy()
        else: self.first_run=False
        self.next_buf=prev_idx; return result

    def release_resources(self):
        print("TensorRTLaneDetector: Releasing resources...")
        if hasattr(self,'ctx') and self.ctx:
            try:print("TensorRTLaneDetector: Popping CUDA Context.");self.ctx.pop();self.ctx=None;print("TensorRTLaneDetector: CUDA Context popped.")
            except Exception as e:print(f"TensorRTLaneDetector: Error popping CUDA context: {e}")
        else:print("TensorRTLaneDetector: No active CUDA context to pop.")
        if hasattr(self,'context'):del self.context
        if hasattr(self,'engine'):del self.engine
        if hasattr(self,'runtime'):del self.runtime
        print("TensorRTLaneDetector: Resources released.")

    def process_output(self,output,cfg,frame_h_orig,frame_w_orig):
        processed_output=output[0][:,::-1,:];prob=scipy.special.softmax(processed_output[:-1,:,:],axis=0)
        idx=(np.arange(cfg.griding_num)+1).reshape(-1,1,1);loc=np.sum(prob*idx,axis=0)
        argmax_output=np.argmax(processed_output,axis=0);loc[argmax_output==cfg.griding_num]=0
        col_sample=np.linspace(0,cfg.img_w-1,cfg.griding_num);col_sample_w=col_sample[1]-col_sample[0]
        lanes_pts_raw_lists=[];lanes_detected=np.zeros(loc.shape[1],dtype=bool)
        for lane_num in range(loc.shape[1]):
            lane_pts=[]
            if np.sum(loc[:,lane_num]>0)>2:
                lanes_detected[lane_num]=True
                for pt_num in range(loc.shape[0]):
                    if loc[pt_num,lane_num]>0:
                        x=(loc[pt_num,lane_num]-1)*col_sample_w
                        y=cfg.img_h*(cfg.row_anchor[cfg.cls_num_per_lane-1-pt_num]/288.0)
                        lane_pts.append((int(round(x)),int(round(y))))
            lanes_pts_raw_lists.append(lane_pts)
        padded_np_placeholder=np.array([])
        return lanes_pts_raw_lists,padded_np_placeholder,lanes_detected

    @staticmethod
    def smooth_lane_points_pandas(lane_pts_list,window_size=5):
        if not lane_pts_list or len(lane_pts_list)<2:return np.array(lane_pts_list,dtype=np.int32)
        df=pd.DataFrame(lane_pts_list,columns=['x','y']);win=min(window_size,len(df))
        df['x_smooth']=df['x'].rolling(window=win,center=True,min_periods=1).mean()
        df.fillna(method='bfill',inplace=True);df.fillna(method='ffill',inplace=True)
        return np.array(df[['x_smooth','y']].values,dtype=np.int32)

    @staticmethod
    def draw_lanes(input_img,lanes_raw_lists,lanes_detected,cfg,Y_REF_FOR_BOUNDARY_CALC,draw_points=True):
        global lane_offset_start_time,lane_offset_duration,current_lane_boundaries,lane_departure_active
        vis=cv2.resize(input_img,(cfg.img_w,cfg.img_h),interpolation=cv2.INTER_LINEAR)
        lane_departure_active=False;ego_pts1_sm,ego_pts2_sm=None,None;x1_ref,x2_ref=np.nan,np.nan
        if len(lanes_detected)>2 and lanes_detected[1] and lanes_detected[2]:
            pts1_raw,pts2_raw=lanes_raw_lists[1],lanes_raw_lists[2]
            if len(pts1_raw)>1 and len(pts2_raw)>1:
                ego_pts1_sm=TensorRTLaneDetector.smooth_lane_points_pandas(pts1_raw,7)
                ego_pts2_sm=TensorRTLaneDetector.smooth_lane_points_pandas(pts2_raw,7)
                if len(ego_pts1_sm)>0 and len(ego_pts2_sm)>0:
                    x1_ref=get_x_at_y(ego_pts1_sm,Y_REF_FOR_BOUNDARY_CALC)
                    x2_ref=get_x_at_y(ego_pts2_sm,Y_REF_FOR_BOUNDARY_CALC)
                    est_width=abs(x2_ref-x1_ref) if pd.notna(x1_ref)and pd.notna(x2_ref)and x2_ref>x1_ref else(cfg.img_w/3.5)
                    center_x=(x1_ref+x2_ref)/2 if pd.notna(x1_ref)and pd.notna(x2_ref)else(cfg.img_w//2)
                    half_safe_w=int((est_width/2)*1.05);lb=max(0,center_x-half_safe_w);rb=min(cfg.img_w,center_x+half_safe_w)
                    current_lane_boundaries=(lb,rb);crossing_thresh,duration_thresh=0.42,0.65
                    lc=TensorRTLaneDetector.check_lane_crossing(ego_pts1_sm,lb,crossing_thresh,'left')
                    rc=TensorRTLaneDetector.check_lane_crossing(ego_pts2_sm,rb,crossing_thresh,'right')
                    if lc or rc:
                        if lane_offset_start_time is None:lane_offset_start_time=time.time()
                        lane_offset_duration=time.time()-lane_offset_start_time
                        if lane_offset_duration>duration_thresh:lane_departure_active=True
                    else:lane_offset_start_time,lane_offset_duration=None,0
        else:current_lane_boundaries,lane_offset_start_time,lane_offset_duration=None,None,0
        if lane_departure_active:cv2.putText(vis,'Lane Departure!',(cfg.img_w//2-150,50),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,255),3,cv2.LINE_AA)
        for i,detected_flag in enumerate(lanes_detected):
            if detected_flag and len(lanes_raw_lists[i])>=2:
                pts_sm=TensorRTLaneDetector.smooth_lane_points_pandas(lanes_raw_lists[i],5)
                color=(0,0,255)if lane_departure_active and(i==1 or i==2)else lane_colors[i%len(lane_colors)]
                cv2.polylines(vis,[pts_sm],False,color,3,cv2.LINE_AA)
                if draw_points:
                    num_pts_draw=max(1,len(pts_sm)//5);step=max(1,len(pts_sm)//num_pts_draw)
                    for pt_idx in range(0,len(pts_sm),step):cv2.circle(vis,tuple(pts_sm[pt_idx]),4,color,-1)
        if current_lane_boundaries:
            lb,rb=current_lane_boundaries
            cv2.line(vis,(int(lb),0),(int(lb),cfg.img_h),(0,255,255),1,cv2.LINE_AA)
            cv2.line(vis,(int(rb),0),(int(rb),cfg.img_h),(0,255,255),1,cv2.LINE_AA)
        if pd.notna(x1_ref)and pd.notna(x2_ref):cv2.line(vis,(int((x1_ref+x2_ref)/2),0),(int((x1_ref+x2_ref)/2),cfg.img_h),(255,0,255),1,cv2.LINE_AA)
        return vis,ego_pts1_sm,ego_pts2_sm

    @staticmethod
    def check_lane_crossing(pts_np,boundary,threshold,direction):
        if pts_np is None or len(pts_np)==0:return False
        valid_pts=pts_np[pts_np[:,0]!=-1]
        if len(valid_pts)==0:return False
        crossed_pts=np.sum(valid_pts[:,0]<boundary)if direction=='left'else np.sum(valid_pts[:,0]>boundary)
        return(crossed_pts/len(valid_pts))>threshold

def get_x_at_y(lane_pts_sm,target_y):
    if lane_pts_sm is None or len(lane_pts_sm)==0:return np.nan
    try:return lane_pts_sm[np.argmin(np.abs(lane_pts_sm[:,1]-target_y)),0]
    except Exception:return np.nan

# STAGE 1: Data Collection Main Function
def main_data_collection():
    cuda.init(); print("CUDA Initialized for Data Collection.")
    engine_path = "ultrafast_lane_detector.trt"; lane_detector = None; cap = None
    output_false_alarms_dir = "false_alarm_frames"
    if not os.path.exists(output_false_alarms_dir): os.makedirs(output_false_alarms_dir)
    
    proc_frames, ego_lanes_count, any_lane_count, departure_count = 0,0,0,0
    total_proc_time = 0.0; frame_nums_plot, lx_coords, rx_coords = [],[],[]
    Y_REF_PLOT_AND_BOUNDARY_CALC = 0 
    model_reported_departures = []

    try:
        lane_detector = TensorRTLaneDetector(engine_path, 'CULANE')
        Y_REF_PLOT_AND_BOUNDARY_CALC = int(lane_detector.cfg.img_h * 0.85)
        video_path = "VIDEO/10.mp4"; cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): print(f"Error: Could not open video {video_path}"); return
        f_w,f_h=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        v_fps,total_v_frames=cap.get(cv2.CAP_PROP_FPS),int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video Info: {f_w}x{f_h} @ {v_fps:.2f}FPS, Total {total_v_frames} frames")
        cv2.namedWindow("Data Collection: Lane Departures", cv2.WINDOW_NORMAL)
        disp_scale=0.6;cv2.resizeWindow("Data Collection: Lane Departures",int(lane_detector.cfg.img_w*disp_scale),int(lane_detector.cfg.img_h*disp_scale))
        ret,frame=cap.read()
        if ret: _ = lane_detector.detect(frame); proc_frames +=1
        else: print("Error: Could not read the first frame"); return
        print("Starting Stage 1: Data Collection for manual review...")
        current_display_frame_num = 1
        while True:
            ret,frame_original_for_saving=cap.read()
            if not ret:print(f"Processed {current_display_frame_num-1} display frames. End of video.");break
            frame=frame_original_for_saving.copy()
            loop_st=time.time();detect_st=time.time();out=lane_detector.detect(frame)
            model_proc_time=time.time()-detect_st
            vis_fr=frame.copy();lx_plot,rx_plot=np.nan,np.nan;ego_det_this_fr=False
            if out is not None:
                raw_lists,_,detected_lanes=lane_detector.process_output(out,lane_detector.cfg,f_h,f_w)
                if np.any(detected_lanes):any_lane_count+=1
                if len(detected_lanes)>2 and detected_lanes[1] and detected_lanes[2]:ego_lanes_count+=1;ego_det_this_fr=True
                vis_fr,sm1,sm2=TensorRTLaneDetector.draw_lanes(vis_fr,raw_lists,detected_lanes,lane_detector.cfg,Y_REF_PLOT_AND_BOUNDARY_CALC)
                if lane_departure_active: # Check global var updated by draw_lanes
                    departure_count+=1
                    save_path=os.path.join(output_false_alarms_dir,f"departure_frame_{current_display_frame_num:04d}.jpg")
                    cv2.imwrite(save_path,vis_fr) # Save the frame that shows "Lane Departure!"
                    model_reported_departures.append(current_display_frame_num)
                if ego_det_this_fr and sm1 is not None and sm2 is not None:
                    lx_plot=get_x_at_y(sm1,Y_REF_PLOT_AND_BOUNDARY_CALC);rx_plot=get_x_at_y(sm2,Y_REF_PLOT_AND_BOUNDARY_CALC)
            else:
                vis_fr=cv2.resize(vis_fr,(lane_detector.cfg.img_w,lane_detector.cfg.img_h),interpolation=cv2.INTER_LINEAR)
                cv2.putText(vis_fr,"No Model Output",(50,150),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2,cv2.LINE_AA)
            frame_nums_plot.append(current_display_frame_num);lx_coords.append(lx_plot);rx_coords.append(rx_plot)
            total_proc_time+=model_proc_time
            # ... (FPS and text overlays from previous main) ...
            m_fps = 1.0/model_proc_time if model_proc_time > 0 else 0; overall_fps = 1.0/(time.time()-loop_st) if (time.time()-loop_st)>0 else 0
            cv2.putText(vis_fr,f"Frame: {current_display_frame_num}/{total_v_frames-1}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2,cv2.LINE_AA)
            cv2.putText(vis_fr,f"ModelFPS: {m_fps:.1f}",(20,80),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2,cv2.LINE_AA)
            cv2.putText(vis_fr,f"OverallFPS: {overall_fps:.1f}",(20,120),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2,cv2.LINE_AA)
            ego_status_text = 'Yes' if ego_det_this_fr else 'No'; ego_status_color = (0,255,0) if ego_det_this_fr else (0,0,255)
            cv2.putText(vis_fr,f"EgoLanes: {ego_status_text}",(20,160),cv2.FONT_HERSHEY_SIMPLEX,1,ego_status_color,2,cv2.LINE_AA)
            cv2.imshow("Data Collection: Lane Departures",cv2.resize(vis_fr,(int(lane_detector.cfg.img_w*disp_scale),int(lane_detector.cfg.img_h*disp_scale))))
            current_display_frame_num+=1
            key=cv2.waitKey(1)
            if key & 0xFF == ord('q'):print("User interrupted data collection.");break
    except Exception as e:print(f"Error in Data Collection: {e}");traceback.print_exc()
    finally:
        print("Cleaning up Data Collection resources...");
        if cap:cap.release()
        if lane_detector:lane_detector.release_resources()
        cv2.destroyAllWindows();plt.close('all')
        actual_bm_frames=current_display_frame_num-1 if'current_display_frame_num'in locals()and current_display_frame_num>1 else 0
        if actual_bm_frames>0:
            print("\n--- Data Collection Run Summary ---")
            # ... (Standard benchmark printout - can be simplified for this stage)
            if model_reported_departures: print(f"\nModel reported lane departures at frames (for manual review): {model_reported_departures}")
            else: print("\nModel reported no lane departures during data collection.")
            # Plotting is still useful here to see overall behavior
            if frame_nums_plot and lx_coords and rx_coords:
                # ... (Standard plotting logic from previous full code) ...
                min_len=min(len(frame_nums_plot),len(lx_coords),len(rx_coords));df=pd.DataFrame({'frame':frame_nums_plot[:min_len],'lx_raw':lx_coords[:min_len],'rx_raw':rx_coords[:min_len]})
                if not df.empty:
                    smoothing_window=15;df['lx_sm']=df['lx_raw'].rolling(smoothing_window,center=True,min_periods=1).mean();df['rx_sm']=df['rx_raw'].rolling(smoothing_window,center=True,min_periods=1).mean()
                    df.fillna(method='bfill',inplace=True);df.fillna(method='ffill',inplace=True)
                    plt.figure(figsize=(15,8));title_suffix="(Night Scene - Data Collection)";plt.plot(df['frame'].to_numpy(),df['lx_raw'].to_numpy(),label='Left Lane X (Raw)',alpha=0.3,c='blue');plt.plot(df['frame'].to_numpy(),df['lx_sm'].to_numpy(),label=f'Left Lane X (Smoothed {smoothing_window}-frame)',c='blue',lw=2);plt.plot(df['frame'].to_numpy(),df['rx_raw'].to_numpy(),label='Right Lane X (Raw)',alpha=0.3,c='red');plt.plot(df['frame'].to_numpy(),df['rx_sm'].to_numpy(),label=f'Right Lane X (Smoothed {smoothing_window}-frame)',c='red',lw=2)
                    y_label_text,y_limit_max='X Coordinate',None
                    if lane_detector and hasattr(lane_detector,'cfg'):y_label_text=f'X Coord (at Y={Y_REF_PLOT_AND_BOUNDARY_CALC}px/cfg_h={lane_detector.cfg.img_h})';y_limit_max=lane_detector.cfg.img_w;plt.axhline(y_limit_max/2,c='gray',ls='--',label='Img Center X (cfg_w/2)')
                    plt.xlabel('Frame Number');plt.ylabel(y_label_text);plt.title(f'Lane X-Coord Variation {title_suffix}');plt.legend();plt.grid(True)
                    if y_limit_max is not None:plt.ylim(0,y_limit_max)
                    plot_fname="data_collection_plot_EN.png";plt.savefig(plot_fname);print(f"\nPlot saved: {plot_fname}")
                    try:plt.show()
                    except Exception as e:print(f"Could not display plot: {e}")
        print("Data Collection stage finished.")

# STAGE 2: Accuracy Penalty Main Function
def main_with_accuracy_penalty():
    cuda.init(); print("CUDA Initialized for Accuracy Penalty run.")
    engine_path = "ultrafast_lane_detector.trt"; lane_detector = None; cap = None
    
    # !!! IMPORTANT: MANUALLY POPULATE THIS LIST AFTER REVIEWING STAGE 1 OUTPUT !!!
    manually_confirmed_false_alarms = [] # e.g., [61, 85, 102] <--- USER MUST EDIT THIS
    if not manually_confirmed_false_alarms:
        print("WARNING: `manually_confirmed_false_alarms` list is empty. Accuracy penalty will not be applied to specific frames.")

    current_heuristic_accuracy = 100.0
    penalty_per_false_alarm = 0.5 # Decrease % for each confirmed false alarm
    
    proc_frames,ego_lanes_count,any_lane_count,departure_count=0,0,0,0
    total_proc_time=0.0;frame_nums_plot,lx_coords,rx_coords=[],[],[]
    Y_REF_PLOT_AND_BOUNDARY_CALC = 0

    try:
        lane_detector = TensorRTLaneDetector(engine_path, 'CULANE')
        Y_REF_PLOT_AND_BOUNDARY_CALC = int(lane_detector.cfg.img_h * 0.85)
        video_path = "VIDEO/10.mp4"; cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): print(f"Error: Could not open video {video_path}"); return
        f_w,f_h=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        v_fps,total_v_frames=cap.get(cv2.CAP_PROP_FPS),int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video Info: {f_w}x{f_h} @ {v_fps:.2f}FPS, Total {total_v_frames} frames")
        cv2.namedWindow("Accuracy Penalty Run", cv2.WINDOW_NORMAL)
        disp_scale=0.6;cv2.resizeWindow("Accuracy Penalty Run",int(lane_detector.cfg.img_w*disp_scale),int(lane_detector.cfg.img_h*disp_scale))
        ret,frame=cap.read()
        if ret: _ = lane_detector.detect(frame); proc_frames +=1
        else: print("Error: Could not read the first frame"); return
        print("Starting Stage 2: Accuracy Penalty run...")
        current_display_frame_num = 1
        while True:
            ret,frame=cap.read()
            if not ret:print(f"Processed {current_display_frame_num-1} display frames. End of video.");break
            loop_st=time.time();detect_st=time.time();out=lane_detector.detect(frame)
            model_proc_time=time.time()-detect_st
            vis_fr=frame.copy();lx_plot,rx_plot=np.nan,np.nan;ego_det_this_fr=False
            if out is not None:
                raw_lists,_,detected_lanes=lane_detector.process_output(out,lane_detector.cfg,f_h,f_w)
                if np.any(detected_lanes):any_lane_count+=1
                if len(detected_lanes)>2 and detected_lanes[1] and detected_lanes[2]:ego_lanes_count+=1;ego_det_this_fr=True
                vis_fr,sm1,sm2=TensorRTLaneDetector.draw_lanes(vis_fr,raw_lists,detected_lanes,lane_detector.cfg,Y_REF_PLOT_AND_BOUNDARY_CALC)
                if lane_departure_active: # Check global var updated by draw_lanes
                    departure_count+=1
                    if current_display_frame_num in manually_confirmed_false_alarms:
                        current_heuristic_accuracy -= penalty_per_false_alarm
                        current_heuristic_accuracy = max(0, current_heuristic_accuracy)
                        print(f"Frame {current_display_frame_num}: Confirmed False Alarm! Accuracy: {current_heuristic_accuracy:.2f}%")
                if ego_det_this_fr and sm1 is not None and sm2 is not None:
                    lx_plot=get_x_at_y(sm1,Y_REF_PLOT_AND_BOUNDARY_CALC);rx_plot=get_x_at_y(sm2,Y_REF_PLOT_AND_BOUNDARY_CALC)
            else:
                vis_fr=cv2.resize(vis_fr,(lane_detector.cfg.img_w,lane_detector.cfg.img_h),interpolation=cv2.INTER_LINEAR)
                cv2.putText(vis_fr,"No Model Output",(50,150),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2,cv2.LINE_AA)
            frame_nums_plot.append(current_display_frame_num);lx_coords.append(lx_plot);rx_coords.append(rx_plot)
            total_proc_time+=model_proc_time
            # ... (FPS and text overlays) ...
            m_fps = 1.0/model_proc_time if model_proc_time > 0 else 0; overall_fps = 1.0/(time.time()-loop_st) if (time.time()-loop_st)>0 else 0
            cv2.putText(vis_fr,f"Heuristic Acc: {current_heuristic_accuracy:.2f}%",(20,200),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2,cv2.LINE_AA) # Yellow text for accuracy
            cv2.putText(vis_fr,f"Frame: {current_display_frame_num}/{total_v_frames-1}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2,cv2.LINE_AA)
            cv2.putText(vis_fr,f"ModelFPS: {m_fps:.1f}",(20,80),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2,cv2.LINE_AA)
            cv2.putText(vis_fr,f"OverallFPS: {overall_fps:.1f}",(20,120),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2,cv2.LINE_AA)
            ego_status_text='Yes' if ego_det_this_fr else 'No';ego_status_color=(0,255,0) if ego_det_this_fr else (0,0,255)
            cv2.putText(vis_fr,f"EgoLanes: {ego_status_text}",(20,160),cv2.FONT_HERSHEY_SIMPLEX,1,ego_status_color,2,cv2.LINE_AA)
            cv2.imshow("Accuracy Penalty Run",cv2.resize(vis_fr,(int(lane_detector.cfg.img_w*disp_scale),int(lane_detector.cfg.img_h*disp_scale))))
            current_display_frame_num+=1
            key=cv2.waitKey(1)
            if key & 0xFF == ord('q'):print("User interrupted penalty run.");break
    except Exception as e:print(f"Error in Accuracy Penalty run: {e}");traceback.print_exc()
    finally:
        print("Cleaning up Penalty Run resources...");
        if cap:cap.release()
        if lane_detector:lane_detector.release_resources()
        cv2.destroyAllWindows();plt.close('all')
        actual_bm_frames=current_display_frame_num-1 if'current_display_frame_num'in locals()and current_display_frame_num>1 else 0
        if actual_bm_frames>0:
            print("\n--- Accuracy Penalty Run Summary ---")
            print(f"Total frames analyzed: {actual_bm_frames}")
            print(f"Average model inference FPS: {actual_bm_frames/total_proc_time if total_proc_time > 0 else 0:.2f}")
            print(f"Final Heuristic Accuracy: {current_heuristic_accuracy:.2f}%")
            # Plotting logic is the same as before, can be reused if desired
            # For brevity, not repeating the full plotting block here, but it would be similar to main_data_collection's plot
            if frame_nums_plot and lx_coords and rx_coords: # Plot for this run too
                min_len=min(len(frame_nums_plot),len(lx_coords),len(rx_coords));df=pd.DataFrame({'frame':frame_nums_plot[:min_len],'lx_raw':lx_coords[:min_len],'rx_raw':rx_coords[:min_len]})
                if not df.empty:
                    # ... (Same plotting code as in main_data_collection, but with different title/filename if needed)
                    smoothing_window=15;df['lx_sm']=df['lx_raw'].rolling(smoothing_window,center=True,min_periods=1).mean();df['rx_sm']=df['rx_raw'].rolling(smoothing_window,center=True,min_periods=1).mean();df.fillna(method='bfill',inplace=True);df.fillna(method='ffill',inplace=True)
                    plt.figure(figsize=(15,8));title_suffix="(Night Scene - Penalty Run)";plt.plot(df['frame'].to_numpy(),df['lx_sm'].to_numpy(),label=f'Left Lane X ',c='blue',lw=2);plt.plot(df['frame'].to_numpy(),df['rx_sm'].to_numpy(),label=f'Right Lane X',c='red',lw=2)
                    y_label_text,y_limit_max='X Coordinate',None
                    if lane_detector and hasattr(lane_detector,'cfg'):y_label_text=f'X Coord (at Y={Y_REF_PLOT_AND_BOUNDARY_CALC}px/cfg_h={lane_detector.cfg.img_h})';y_limit_max=lane_detector.cfg.img_w;plt.axhline(y_limit_max/2,c='gray',ls='--',label='Img Center X (cfg_w/2)')
                    plt.xlabel('Frame Number');plt.ylabel(y_label_text);plt.title(f'Lane X-Coord Variation {title_suffix}');plt.legend();plt.grid(True)
                    if y_limit_max is not None:plt.ylim(0,y_limit_max)
                    plot_fname="penalty_run_plot_EN.png";plt.savefig(plot_fname);print(f"\nPlot saved: {plot_fname}")
                    try:plt.show()
                    except Exception as e:print(f"Could not display plot: {e}")

        print("Accuracy Penalty stage finished.")


if __name__ == "__main__":
    # STEP 1: Run data collection first to identify false alarms
    # main_data_collection() 
    # After running Stage 1, review "false_alarm_frames" and console output,
    # then populate `manually_confirmed_false_alarms` in `main_with_accuracy_penalty`.

    # STEP 2: Then run the accuracy penalty version with your list of false alarms
    main_with_accuracy_penalty()