import time
import random
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional

@dataclass
class PulseDescriptorWord:
    """Standard EW metadata packet generated when a pulse is emitted."""
    tick: int
    emitter_id: str
    emitter_type: str
    band_index: int
    center_freq_ghz: float
    power_dbm: float
    pulse_width_us: float
    priority: int  # 1 (Low) to 5 (Critical Threat)


class BaseEmitter:
    """Base class for all synthetic RF emitters."""
    def __init__(self, emitter_id: str, emitter_type: str, band: int, power_dbm: float, priority: int):
        self.emitter_id = emitter_id
        self.emitter_type = emitter_type
        self.band = band
        self.base_power_dbm = power_dbm
        self.priority = priority

    def step(self, tick: int) -> Optional[PulseDescriptorWord]:
        raise NotImplementedError

    def _create_pdw(self, tick: int, band: int, pw_us: float) -> PulseDescriptorWord:
        # Add realistic signal fading / atmospheric attenuation (+/- 2.5 dB)
        actual_power = round(self.base_power_dbm + random.uniform(-2.5, 2.5), 2)
        # Map band index (0-15) to GHz (2.0 GHz to 18.0 GHz)
        freq_ghz = round(2.5 + band * 1.0 + random.uniform(-0.1, 0.1), 3)
        return PulseDescriptorWord(
            tick=tick,
            emitter_id=self.emitter_id,
            emitter_type=self.emitter_type,
            band_index=band,
            center_freq_ghz=freq_ghz,
            power_dbm=actual_power,
            pulse_width_us=pw_us,
            priority=self.priority
        )


class SurveillanceRadar(BaseEmitter):
    """
    Simulates a rotating search radar.
    Emits a burst of pulses only when its main beam sweeps past the EW receiver.
    """
    def __init__(self, emitter_id: str, band: int, rotation_period: int, beam_dwell: int, pri: int):
        super().__init__(emitter_id, "Surveillance Radar", band, power_dbm=-45.0, priority=2)
        self.rotation_period = rotation_period  # Ticks for 360-degree antenna rotation
        self.beam_dwell = beam_dwell            # Ticks the beam points at receiver
        self.pri = pri                          # Pulse Repetition Interval inside the beam

    def step(self, tick: int) -> Optional[PulseDescriptorWord]:
        cycle_pos = tick % self.rotation_period
        if cycle_pos < self.beam_dwell:
            if (cycle_pos % self.pri) == 0:
                return self._create_pdw(tick, self.band, pw_us=12.5)
        return None


class FireControlRadar(BaseEmitter):
    """
    Simulates a high-threat missile/fire-control radar.
    Remains silent for long periods, then suddenly locks on with a rapid, jittered pulse train.
    """
    def __init__(self, emitter_id: str, band: int):
        super().__init__(emitter_id, "Fire-Control Radar (LOCK)", band, power_dbm=-30.0, priority=5)
        self.is_locked = False
        self.lock_timer = 0
        self.next_pulse_tick = 0

    def step(self, tick: int) -> Optional[PulseDescriptorWord]:
        # Random 1.5% chance per tick to suddenly initiate a target lock when idle
        if not self.is_locked:
            if random.random() < 0.015:
                self.is_locked = True
                self.lock_timer = random.randint(15, 30)  # Locks on for 15-30 ticks
                self.next_pulse_tick = tick
            return None

        # Active lock-on phase: high PRF with staggered/jittered PRI to defeat jamming
        if self.lock_timer > 0:
            self.lock_timer -= 1
            if tick >= self.next_pulse_tick:
                # Jittered PRI (1 to 3 ticks)
                self.next_pulse_tick = tick + random.choice([1, 2, 2, 3])
                return self._create_pdw(tick, self.band, pw_us=1.2)
        else:
            self.is_locked = False
        return None


class FrequencyHoppingRadio(BaseEmitter):
    """
    Simulates a tactical military FHSS (Frequency Hopping Spread Spectrum) transceiver.
    Jumps across a pseudo-random hopset of channels every few ticks.
    """
    def __init__(self, emitter_id: str, hopset: List[int], hop_dwell: int):
        super().__init__(emitter_id, "FHSS Tactical Comms", hopset[0], power_dbm=-55.0, priority=3)
        self.hopset = hopset
        self.hop_dwell = hop_dwell
        self.current_band = hopset[0]

    def step(self, tick: int) -> Optional[PulseDescriptorWord]:
        # Hop to a new frequency channel every `hop_dwell` ticks
        if tick % self.hop_dwell == 0:
            self.current_band = random.choice(self.hopset)
        
        # Transmits bursts 70% of the time during a dwell
        if random.random() < 0.70:
            return self._create_pdw(tick, self.current_band, pw_us=50.0)
        return None


class ContinuousTelemetryLink(BaseEmitter):
    """
    Simulates a persistent UAV / Drone command & video downlink.
    Always active on a fixed channel with steady low-priority packets.
    """
    def __init__(self, emitter_id: str, band: int, interval: int = 3):
        super().__init__(emitter_id, "UAV Downlink", band, power_dbm=-50.0, priority=1)
        self.interval = interval

    def step(self, tick: int) -> Optional[PulseDescriptorWord]:
        if tick % self.interval == 0:
            return self._create_pdw(tick, self.band, pw_us=25.0)
        return None


class SpectrumEnvironmentGenerator:
    """
    Master electromagnetic environment generator.
    Outputs both raw band power levels (for RL state/waterfall) and exact PDW ground truth.
    """
    def __init__(self, num_bands: int = 16, noise_floor_dbm: float = -95.0):
        self.num_bands = num_bands
        self.noise_floor_dbm = noise_floor_dbm
        self.tick = 0

        # Populate the battlespace with diverse emitters
        self.emitters: List[BaseEmitter] = [
            SurveillanceRadar("RADAR_EARLY_WARN_1", band=1, rotation_period=60, beam_dwell=8, pri=2),
            SurveillanceRadar("RADAR_COASTAL_2", band=11, rotation_period=85, beam_dwell=10, pri=2),
            FireControlRadar("SAM_TRACKER_XBAND", band=7),   # Critical sudden threat in Band 7
            FireControlRadar("AIRBORNE_INTERCEPT", band=14), # Critical sudden threat in Band 14
            FrequencyHoppingRadio("TAC_NET_ALPHA", hopset=[3, 5, 8, 12, 15], hop_dwell=4),
            ContinuousTelemetryLink("DRONE_FEED_01", band=2, interval=2),
        ]

    def step(self) -> Dict:
        """Advances the RF environment by 1 discrete time step."""
        # 1. Start with Gaussian thermal receiver noise across all 16 bands
        band_power_dbm = np.random.normal(loc=self.noise_floor_dbm, scale=1.5, size=self.num_bands)
        active_pdws: List[PulseDescriptorWord] = []
        ground_truth_mask = np.zeros(self.num_bands, dtype=int)
        priority_mask = np.zeros(self.num_bands, dtype=int)

        # 2. Query every emitter for transmissions at the current tick
        for emitter in self.emitters:
            pdw = emitter.step(self.tick)
            if pdw is not None:
                active_pdws.append(pdw)
                ground_truth_mask[pdw.band_index] = 1
                priority_mask[pdw.band_index] = max(priority_mask[pdw.band_index], pdw.priority)
                
                # Combine signal power with noise floor (take max dBm in band)
                if pdw.power_dbm > band_power_dbm[pdw.band_index]:
                    band_power_dbm[pdw.band_index] = pdw.power_dbm

        frame_data = {
            "tick": self.tick,
            "band_power_dbm": np.round(band_power_dbm, 2).tolist(),  # Input for waterfall heatmap
            "ground_truth_mask": ground_truth_mask.tolist(),          # Binary [0, 1, 0...] for RL reward
            "priority_mask": priority_mask.tolist(),                  # Threat weights per band
            "pdws": [vars(p) for p in active_pdws]                    # Detailed intercepted metadata
        }

        self.tick += 1
        return frame_data


# --- REAL-TIME EXECUTION TEST ---
if __name__ == "__main__":
    env = SpectrumEnvironmentGenerator(num_bands=16)
    print("Starting Synthetic Electromagnetic Environment Simulation...\n")

    try:
        for _ in range(30):  # Run for 30 time ticks as a quick test
            data = env.step()
            active_bands = [i for i, val in enumerate(data["ground_truth_mask"]) if val == 1]
            
            print(f"[Tick {data['tick']:03d}] Active Bands: {str(active_bands):<18} | Transmissions: {len(data['pdws'])}")
            for pdw in data["pdws"]:
                print(f"    -> {pdw['emitter_id']:<20} | Band {pdw['band_index']:02d} ({pdw['center_freq_ghz']} GHz) "
                      f"| Power: {pdw['power_dbm']} dBm | PW: {pdw['pulse_width_us']} µs | Priority: {pdw['priority']}")
            
            time.sleep(0.15)  # Simulate real-time tick pacing (150ms)
    except KeyboardInterrupt:
        print("\nSimulation stopped.")