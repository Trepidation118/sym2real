import os
import imageio

class VideoRecorder(object):
    def __init__(self, root_dir, height=256, width=256, camera_id=0, fps=30):
        self.save_dir = self.make_dir(root_dir, "video") if root_dir else None
        self.height = height
        self.width = width
        self.camera_id = camera_id
        self.fps = fps
        self.frames = []

    def make_dir(self, root_dir, dir_name):
        if root_dir is None:
            return None
        dir_path = os.path.join(root_dir, dir_name)
        os.makedirs(dir_path, exist_ok=True)
        return dir_path

    def init(self, enabled=True):
        self.frames = []
        self.enabled = self.save_dir is not None and enabled

    def record(self, env):
        if self.enabled:
            frame = env.render()  # Render the environment
            self.frames.append(frame)

    def save(self, file_name):
        """Save video synchronously to avoid threading/subprocess issues with JAX."""
        if self.enabled:
            path = os.path.join(self.save_dir, file_name)
            # Save video synchronously to avoid fork issues
            self._save_video(path)

    def _save_video(self, path):
        """Save video using imageio without threading."""
        try:
            # Configure imageio for high quality output
            imageio.mimsave(
                path, 
                self.frames, 
                fps=self.fps, 
                codec='libx264',
                quality=10,  # Highest quality (0-10 scale)
                pixelformat='yuv420p',
                ffmpeg_params=['-crf', '0', '-preset', 'veryslow']  # Lossless compression
            )
        except Exception as e:
            print(f"Warning: Could not save video {path}: {e}")
            # Fallback: save as individual frames
            self._save_frames_fallback(path)
    
    def _save_frames_fallback(self, path):
        """Fallback method to save individual frames if video saving fails."""
        base_path = path.replace('.mp4', '')
        for i, frame in enumerate(self.frames):
            frame_path = f"{base_path}_frame_{i:04d}.png"
            try:
                imageio.imwrite(frame_path, frame)
            except Exception as e:
                print(f"Warning: Could not save frame {frame_path}: {e}")
