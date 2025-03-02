from moviepy import VideoFileClip
import pandas as pd

from utils.data_load import load_mkv_file

# Load Friends Season 1 Episode 1 video data
movie_path = "./data/tutorial/movies/friends_s01e01a.mkv"
video_path = "data/tutorial/movies/friends_s01e01a.mkv"  # Adjust path as needed
print("\nLoading Friends Season 1 Episode 1...")
load_mkv_file(video_path)

transcript_path = "./data/tutorial/transcripts/friends/s1/friends_s01e01a.tsv"
transcript_df = pd.read_csv(transcript_path, sep='\t')

print(transcript_df.head())


clip = VideoFileClip(movie_path)
audio = clip.audio
audio_duration = audio.duration
audio_fps = audio.fps
print("\n>>> Audio Information <<<")
print(f"Audio Duration: {audio_duration:.2f} seconds")
print(f"Audio FPS (Sample Rate): {audio_fps} Hz")

clip.close()
