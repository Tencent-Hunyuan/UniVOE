from .operators import *
import os, torch, json, pandas, random, warnings


class UnifiedDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        base_path=None, metadata_path=None,
        repeat=1,
        data_file_keys=tuple(),
        main_data_operator=lambda x: x,
        special_operator_map=None,
        max_data_items=None,
    ):
        self.base_path = base_path
        self.metadata_path = metadata_path
        self.repeat = repeat
        self.data_file_keys = data_file_keys
        self.main_data_operator = main_data_operator
        self.cached_data_operator = LoadTorchPickle()
        self.special_operator_map = {} if special_operator_map is None else special_operator_map
        self.max_data_items = max_data_items
        self.data = []
        self.cached_data = []
        self.load_from_cache = metadata_path is None
        self.load_metadata(metadata_path)
    
    @staticmethod
    def default_image_operator(
        base_path="",
        max_pixels=1920*1080, height=None, width=None,
        height_division_factor=16, width_division_factor=16,
    ):
        return RouteByType(operator_map=[
            (str, ToAbsolutePath(base_path) >> LoadImage() >> ImageCropAndResize(height, width, max_pixels, height_division_factor, width_division_factor)),
            (list, SequencialProcess(ToAbsolutePath(base_path) >> LoadImage() >> ImageCropAndResize(height, width, max_pixels, height_division_factor, width_division_factor))),
        ])
    
    @staticmethod
    def default_video_operator(
        base_path="",
        max_pixels=1920*1080, height=None, width=None,
        height_division_factor=16, width_division_factor=16,
        num_frames=81, time_division_factor=4, time_division_remainder=1,
        frame_rate=24, fix_frame_rate=False,
        auto_swap_orientation=False,
    ):
        return RouteByType(operator_map=[
            (str, ToAbsolutePath(base_path) >> RouteByExtensionName(operator_map=[
                (("jpg", "jpeg", "png", "webp"), LoadImage() >> ImageCropAndResize(height, width, max_pixels, height_division_factor, width_division_factor, auto_swap_orientation) >> ToList()),
                (("gif",), LoadGIF(
                    num_frames, time_division_factor, time_division_remainder,
                    frame_processor=ImageCropAndResize(height, width, max_pixels, height_division_factor, width_division_factor, auto_swap_orientation),
                )),
                (("mp4", "avi", "mov", "wmv", "mkv", "flv", "webm"), LoadVideo(
                    num_frames, time_division_factor, time_division_remainder,
                    frame_processor=ImageCropAndResize(height, width, max_pixels, height_division_factor, width_division_factor, auto_swap_orientation),
                    frame_rate=frame_rate, fix_frame_rate=fix_frame_rate,
                )),
            ])),
        ])
        
    def search_for_cached_data_files(self, path):
        for file_name in os.listdir(path):
            subpath = os.path.join(path, file_name)
            if os.path.isdir(subpath):
                self.search_for_cached_data_files(subpath)
            elif subpath.endswith(".pth"):
                self.cached_data.append(subpath)
    
    def load_metadata(self, metadata_path):
        if metadata_path is None:
            print("No metadata_path. Searching for cached data files.")
            self.search_for_cached_data_files(self.base_path)
            print(f"{len(self.cached_data)} cached data files found.")
        elif metadata_path.endswith(".json"):
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            self.data = metadata
        elif metadata_path.endswith(".jsonl"):
            metadata = []
            with open(metadata_path, 'r') as f:
                for line in f:
                    metadata.append(json.loads(line.strip()))
            self.data = metadata
        else:
            metadata = pandas.read_csv(metadata_path)
            self.data = [metadata.iloc[i].to_dict() for i in range(len(metadata))]

    # Maximum number of retries when a sample fails to load (corrupted file, IO error, etc.)
    _MAX_LOAD_RETRIES = 10

    def __getitem__(self, data_id):
        for attempt in range(self._MAX_LOAD_RETRIES):
            try:
                return self._load_sample(data_id)
            except Exception as e:
                # Identify which file caused the failure for logging
                sample_info = ""
                try:
                    raw = self.data[data_id % len(self.data)] if not self.load_from_cache else {}
                    if isinstance(raw, dict):
                        # Show first file key that has a value for context
                        for k in self.data_file_keys:
                            v = raw.get(k)
                            if v and isinstance(v, str):
                                sample_info = f" (file={v})"
                                break
                except Exception:
                    pass

                warnings.warn(
                    f"[UnifiedDataset] Failed to load sample {data_id}{sample_info} "
                    f"(attempt {attempt+1}/{self._MAX_LOAD_RETRIES}): "
                    f"{type(e).__name__}: {e}"
                )
                # Pick a different random index for the next retry
                data_id = random.randint(0, len(self) - 1)

        # All retries exhausted — this should be extremely rare (10 consecutive
        # random samples all corrupted). Raise so the training doesn't silently
        # produce garbage, but the error message makes the root cause obvious.
        raise RuntimeError(
            f"[UnifiedDataset] Failed to load a valid sample after "
            f"{self._MAX_LOAD_RETRIES} retries. Last attempted data_id={data_id}. "
            f"This indicates widespread data corruption — check dataset integrity."
        )

    def _load_sample(self, data_id):
        """Core sample loading logic (no error handling — caller wraps with retries)."""
        if self.load_from_cache:
            data = self.cached_data[data_id % len(self.cached_data)]
            data = self.cached_data_operator(data)
        else:
            data = self.data[data_id % len(self.data)].copy()
            for key in self.data_file_keys:
                if key in data:
                    val = data[key]
                    # Skip NaN / empty values (e.g. tail_reference_image missing in some datasets)
                    if val is None or (isinstance(val, float) and val != val) or val == "":
                        data[key] = None
                        continue
                    # Preserve original file path for debugging / logging
                    if isinstance(val, str):
                        path_key = f"_path_{key}"
                        data[path_key] = os.path.join(self.base_path, val) if self.base_path else val
                    if key in self.special_operator_map:
                        data[key] = self.special_operator_map[key](data[key])
                    elif key in self.data_file_keys:
                        data[key] = self.main_data_operator(data[key])
        return data

    def __len__(self):
        if self.max_data_items is not None:
            return self.max_data_items
        elif self.load_from_cache:
            return len(self.cached_data) * self.repeat
        else:
            return len(self.data) * self.repeat
        
    def check_data_equal(self, data1, data2):
        # Debug only
        if len(data1) != len(data2):
            return False
        for k in data1:
            if data1[k] != data2[k]:
                return False
        return True
