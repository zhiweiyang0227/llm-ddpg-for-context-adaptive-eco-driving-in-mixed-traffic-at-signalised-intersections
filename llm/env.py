# -*- coding: utf-8 -*-
"""
Created on Tue May  3 12:22:28 2022

@author: s4680600
"""
import math
import os
import numpy as np
import copy
import pandas as pd
class Env(object):
    def __init__(self, TTC_threshold, tl_pos=470., phase_time=(16,19,46), cycle=90):
        self.TL_pos = float(tl_pos)
        self.phase_time = tuple(phase_time)
        self.signal_cycle = cycle
        self.action_Bound = 4
        self.n_actions = 1
        self.timeWindow = 1
        self.penalty = 1
        self.TTC_threshold = TTC_threshold
        self.weight_keys = (
            "w_safe",
            "w_fuel",
            "w_efficiency",
            "w_tl",
            "w_comfort",
            "w_action",
        )
        self.reward_weights = {
            "w_tl": 1.0 / 6.0,
            "w_safe": 1.0 / 6.0,
            "w_fuel": 1.0 / 6.0,
            "w_efficiency": 1.0 / 6.0,
            "w_comfort": 1.0 / 6.0,
            "w_action": 1.0 / 6.0,
        }
        self.speed_limit = 50 / 3.6
        self.speed_target = float(os.environ.get("RL_SPEED_TARGET_MPS", "8.4"))
        self.last_reward_terms = {}
        self.last_weighted_reward = 0.0
        self.last_monitor_reward = 0.0
        self.n_features = 6 * self.timeWindow + len(self.weight_keys) + 3

    def set_reward_weights(self, weights):
        self.reward_weights = dict(weights)


    def get_reward_weights(self):
        return dict(self.reward_weights)

    def _weight_vector(self):
        return np.array([self.reward_weights[key] for key in self.weight_keys], dtype=np.float32)



    def _monitor_reward_feature(self):
        return np.array([self.last_monitor_reward], dtype=np.float32)

    def _time_headway_feature(self):
        space = float(self.currentState[0])
        svSpd = max(float(self.currentState[1]), 0.1)
        return np.array([space / svSpd], dtype=np.float32)

    def _current_ttc_closing_feature(self):
        # Cap TTC at 20 s, including when the ego vehicle is not closing.
        ttc = float(self.TTC) if hasattr(self, "TTC") else np.inf
        if not np.isfinite(ttc) or ttc < 0:
            ttc = 20.0
        return np.array([min(ttc, 20.0)], dtype=np.float32)

    def _compose_observation(self):
        # Equation (4) places headway and TTC before the signal features.
        return np.hstack((
            np.asarray(self.currentState[:3], dtype=np.float32),
            self._time_headway_feature(),
            self._current_ttc_closing_feature(),
            np.asarray(self.currentState[3:], dtype=np.float32),
            self._weight_vector(),
            self._monitor_reward_feature(),
        ))

    def get_llm_state(self):
        space, svSpd, relSpd, d_tl, g_s, g_e = self.currentState
        current_time = float(self.SimTimeData[max(self.timeStep - 1, 0)]) if hasattr(self, "SimTimeData") else 0.0
        signal_phase, _ = self.TL(current_time)
        leader_speed = svSpd - relSpd
        return {
            "space": float(space),
            "sv_speed": float(svSpd),
            "rel_speed": float(relSpd),
            "leader_speed": float(leader_speed),
            "distance_to_light": float(d_tl),
            "green_start_in": float(g_s),
            "green_end_in": float(g_e),
            "signal_phase": str(signal_phase),
            "sim_time": current_time,
        }



    def reset(self, data):
        temp = data[:self.timeWindow, [0,1,2]]
        _, fut_TL = self.TL(data[0,5])
        
        v_limit_TL = []
        v_limit = None
        for i in range(4):
            # Spatial episodes can start downstream of the stop line.
            dt_signal = fut_TL[i]-data[0,5]
            v_limit_TL.append(self.speed_limit if dt_signal == 0 else
                              min(self.speed_limit, max(0., self.TL_pos-data[0,7])/dt_signal))
        if pd.Interval(v_limit_TL[1],v_limit_TL[0]).overlaps(pd.Interval(0,50/3.6)):
            fut_g = [fut_TL[0],fut_TL[1]]
            v_limit = [max(v_limit_TL[1],0),min(v_limit_TL[0],50/3.6)]
        elif pd.Interval(v_limit_TL[3],v_limit_TL[2]).overlaps(pd.Interval(0,50/3.6)):
            fut_g = [fut_TL[2],fut_TL[3]]
            v_limit = [max(v_limit_TL[3],0),min(v_limit_TL[2],50/3.6)]
        else:
            fut_g = [fut_TL[0],fut_TL[1]]

        temp = np.append(temp,[[self.TL_pos-data[0,7], fut_g[0]-data[0,5],fut_g[1]-data[0,5]]],axis = 1).reshape(1, self.timeWindow * 6)
        temp = temp[0, :]
        self.currentState = temp[-6:]
        relSpd = self.currentState[2]
        space = self.currentState[0]
        if abs(relSpd) < 1e-8:
            self.TTC = np.inf
        else:
            self.TTC = space / relSpd
        self.isCollision = 0
        self.TimeLen = data.shape[0]
        self.lastAction = data[0,6]
        self.cut_in_time = None
        self.timeStep = self.timeWindow
        self.LVSpdData = data[:, 3]
        self.LVAccData = np.zeros(data[:, 0].shape)

        self.SimSpaceData = np.zeros(data[:, 0].shape)
        self.SimSpeedData = np.zeros(data[:,1].shape)
        self.SimPosData = np.zeros(data[:, 0].shape)
        self.SimTimeData = np.zeros(data[:, 0].shape)
        self.SimScoreTLData = np.zeros(data[:, 0].shape)
        self.SimJerkData = np.zeros(data[:, 0].shape)
        self.SimTTCData = np.zeros(data[:, 0].shape)
        self.SimGreenStartData = np.zeros(data[:, 0].shape)
        self.SimGreenEndData = np.zeros(data[:, 0].shape)
        self.SimSpaceData[0] = data[0,0]
        self.SimSpeedData[0] = data[0,1]
        self.SimPosData[0] = data[0,7]
        self.SimTimeData[0] = data[0,5]
        self.SimScoreTLData[0] = 0 
        self.SimJerkData[0] = 0 
        self.SimTTCData[0] = self.TTC
        self.SimGreenStartData[0] = fut_g[0]
        self.SimGreenEndData[0] = fut_g[1]
        self.LVAccData[0] = 0.0
        self.s = self._compose_observation()
        return self.s, self.lastAction
    
    def TL(self, time):

        cycle = self.signal_cycle

        phase_time = self.phase_time

        if phase_time[0] <= (time+cycle) % cycle < phase_time[1]:
            TLcolor = "yellow"
            g = time
            r = time + (phase_time[1] - (time+cycle) % cycle)
            g_next = time + (phase_time[2] - (time+cycle) % cycle)
        elif phase_time[1] <= (time+cycle) % cycle < phase_time[2]:
            TLcolor = "red"
            g = time + (phase_time[2] - (time+cycle) % cycle)
            r = time - ((time+cycle) % cycle-phase_time[1])+cycle
            g_next = time + (phase_time[2] - (time+cycle) % cycle) + cycle
        else:
            TLcolor = "green"
            g = time
            if (time+cycle) % cycle<phase_time[0]:
                r=time + (phase_time[1] - (time+cycle) % cycle)
                g_next = time - (time+cycle) % cycle + cycle
            else:
                r = time - ((time+cycle) % cycle-phase_time[1])+cycle
                g_next = time - ((time+cycle) % cycle - phase_time[2]) + cycle
            
        return TLcolor, [g,r,g_next,g_next+cycle-phase_time[2]+phase_time[0]]
    
    def step(self, action, total_fuel, dis, data, TTC_violate, fTTC_total):
        def fuel_model(v, a):
            R = 1.2256/25.92*0.3*(0.85*2.015*1.748)*(v*3.6)**2+2000*9.8067*1.75/1000*(0.0328*v*3.6+4.575)+2000*9.8067*0
            P = max(0,(R+1.04*2000*a)/3600/0.9*v*3.6)
            fuel_r = 0.000341+0.0000583*P+0.000001*P*P
            return fuel_r

        self.timeStep += 1
        time = data[self.timeStep-1,5]
        LVSpd = self.LVSpdData[self.timeStep-1]
        step_duration = (data[self.timeStep-1,5]-data[self.timeStep-2,5])
        svSpd = self.currentState[1] + action*step_duration
        fuel_rate = fuel_model(self.currentState[1], action)
        total_fuel += fuel_rate*step_duration
        dis = dis + self.currentState[1]*step_duration + 0.5*action*step_duration**2
        jerk = (action - self.lastAction) / step_duration
        

        relSpd = svSpd-LVSpd
        space = data[self.timeStep-1, 7]+data[self.timeStep-1, 0]-data[0,7]-dis
        self.space = space
        self.avgVehLen = (data[self.timeStep-2,8]+data[self.timeStep-2,11])*0.5
        if abs(svSpd) < 1e-8:
            hdw = np.inf
        else:
            hdw = (space + self.avgVehLen) / svSpd

        if abs(relSpd) < 1e-8:
            self.TTC = np.inf
        else:
            self.TTC = space / relSpd
        # A drop in the observed leader position marks a cut-in.
        if data[self.timeStep-1,7]+data[self.timeStep-1,0]<data[self.timeStep-2,7]+data[self.timeStep-2,0]:
            self.cut_in_time = time
        # Waive the collision penalty for 3.5 s after a cut-in.
        if space < 0:
            self.isCollision = 1
            if self.cut_in_time is not None:
                if time -self.cut_in_time<3.5:
                    fCol = 0
                else:
                    fCol = - self.penalty * self.isCollision
            else:
                fCol = - self.penalty * self.isCollision
        else:
            fCol = 0
            
        LVSpd_pre = self.LVSpdData[self.timeStep-2]
        self.LVAccData[self.timeStep-1] = (LVSpd - LVSpd_pre) / step_duration
        self.SimSpaceData[self.timeStep-1] = space
        self.SimSpeedData[self.timeStep-1] = svSpd
        self.SimPosData[self.timeStep-1] = dis+data[0,7]
        self.SimTimeData[self.timeStep-1] = time
        self.SimJerkData[self.timeStep-1] = jerk
        self.SimTTCData[self.timeStep-1] = self.TTC
        

        v_limit_TL = []
        v_limit = None
        if dis+data[0,7]<=self.TL_pos:
            curr_TL, fut_TL = self.TL(time)
            d_tl = self.TL_pos-data[0,7]-dis
            for i in range(4):
                v_limit_TL.append(((self.TL_pos-data[0,7]-dis))/(fut_TL[i]-time))
            if pd.Interval(float(v_limit_TL[1]),float(v_limit_TL[0])).overlaps(pd.Interval(0,50/3.6)):
                fut_g = [fut_TL[0],fut_TL[1]]
                v_limit = [max(v_limit_TL[1],0),min(v_limit_TL[0],50/3.6)]
                if svSpd >=v_limit[0] and svSpd<=v_limit[1]:
                    fTL = (1.5-0.5)/(v_limit[1]-v_limit[0])*svSpd+0.5-v_limit[0]/(v_limit[1]-v_limit[0])
                else:
                    fTL = -1
            elif pd.Interval(float(v_limit_TL[3]),float(v_limit_TL[2])).overlaps(pd.Interval(0,50/3.6)):
                fut_g = [fut_TL[2],fut_TL[3]]
                v_limit = [max(v_limit_TL[3],0),min(v_limit_TL[2],50/3.6)]
                if svSpd >=v_limit[0] and svSpd<=v_limit[1]:
                    fTL = (1.5-0.5)/(v_limit[1]-v_limit[0])*svSpd+0.5-v_limit[0]/(v_limit[1]-v_limit[0])
                else:
                    fTL = -1
            else:
                fut_g = [fut_TL[0],fut_TL[1]]
                fTL = 0
        else:
            d_tl = self.TL_pos-data[0,7]-dis
            passed_idx = np.argwhere((1 < self.SimPosData) & (self.SimPosData <= self.TL_pos))
            if passed_idx.size > 0:
                last_valid_idx = int(passed_idx[-1][0])
                fut_g = [self.SimGreenStartData[last_valid_idx],
                         self.SimGreenEndData[last_valid_idx]]
                fTL = self.SimScoreTLData[last_valid_idx]
            else:
                fut_g = [self.SimGreenStartData[self.timeStep-2], self.SimGreenEndData[self.timeStep-2]]
                fTL = self.SimScoreTLData[self.timeStep-2]
        self.SimScoreTLData[self.timeStep-1] = fTL
        self.SimGreenStartData[self.timeStep-1] = fut_g[0]
        self.SimGreenEndData[self.timeStep-1] = fut_g[1]
        self.currentState=[space, svSpd, relSpd, d_tl, fut_g[0]-time, fut_g[1]-time]
        

        fJerk=-1*(abs(jerk)/((4+4)/0.04))**(1/4)
        fAcc = -1*(abs(action)/4)**(1/2)
        self.lastAction = action

        # Penalize only nonnegative TTC at or below the safety threshold.
        if self.TTC >= 0 and self.TTC <= self.TTC_threshold:
            TTC_violate+=1
            fTTC = 1*((self.TTC/self.TTC_threshold)**2-1)
            fTTC_total += fTTC
        else:
            TTC_violate+=0
            fTTC_total += 0
            fTTC = 0
        self.traveledTime = (data[self.timeStep-1,5]-data[0,5])
        # Scale squared average speed by the squared speed limit.
        unsafe_eff_scale = 1.0
        elapsed_time = max(data[self.timeStep-1,5]-data[0,5], 1e-8)
        fEff = (dis / elapsed_time) ** 2 / (self.speed_limit ** 2)
        fuel_step_ml = fuel_rate * step_duration * 1000
        distance_step_m = max(self.currentState[1] * step_duration + 0.5 * action * step_duration ** 2, 0.0)
        if fuel_step_ml > 1e-8:
            fuel_step_rate = distance_step_m / fuel_step_ml
        else:
            fuel_step_rate = 0.0

        # Apply the fuel reward to cumulative distance per millilitre.
        fFuel = (math.log(dis/(max(total_fuel,0.0)*1000)+1,25))**5
        safe_for_fuel_speed_bonus = self.TTC < 0 or self.TTC >= self.TTC_threshold or not np.isfinite(self.TTC)
        if not safe_for_fuel_speed_bonus:
            fEff *= unsafe_eff_scale

        reward_terms = {
            "w_comfort": fJerk,
            "w_action": fAcc,
            "w_tl": fTL,
            "w_fuel": fFuel,
            "w_efficiency": fEff,
            "w_safe": fCol if space < 0 else fTTC,
        }
        self.last_reward_terms = dict(reward_terms)
        reward = sum(self.reward_weights[key] * reward_terms[key] for key in reward_terms)
        monitor_reward = sum(reward_terms.values())
        self.last_weighted_reward = reward
        self.last_monitor_reward = monitor_reward
        self.s = self._compose_observation()
        
        rewardInfo = [self.TTC, hdw, jerk, fTTC, fEff, fJerk, fAcc, total_fuel, fFuel, fTL, dis, fCol, TTC_violate, fTTC_total, reward, monitor_reward]
        
        if self.timeStep == self.TimeLen or self.isCollision == 1:
            done = True
            bootstrap_mask = 0.0
            a_bound_jerk = None
            a_bound_v = None
        else:
            step_duration_next = (data[self.timeStep,5]-data[self.timeStep-1,5])
            a_bound_jerk = [action-step_duration_next*10,action+step_duration_next*10] 
            a_bound_v=[-self.currentState[1]/step_duration_next,(50/3.6-self.currentState[1])/step_duration_next]
            done = False
            bootstrap_mask = 1.0
        s_=self.s

        return s_, reward, done, rewardInfo ,a_bound_jerk,a_bound_v, bootstrap_mask
