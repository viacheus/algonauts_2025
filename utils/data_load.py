import os
from tqdm import tqdm
import math
import pandas as pd
import h5py
import numpy as np
from moviepy.editor import VideoFileClip


def load_mkv_file(movie_path):
    """Load video and audio data from the given .mkv movie file"""
    
    # Verify file exists first
    if not os.path.exists(movie_path):
        print(f"Error: File does not exist at path: {movie_path}")
        return

    try:
        # Try to read the video file using moviepy
        with VideoFileClip(movie_path) as video:
            # Extract video information
            video_fps = video.fps
            video_width, video_height = video.size
            video_duration = video.duration
            video_total_frames = int(video_duration * video_fps)
            video_duration_minutes = video_duration / 60

            print(">>> Video Information <<<")
            print(f"Video FPS: {video_fps}")
            print(f"Video Resolution: {video_width}x{video_height}")
            print(f"Total Frames: {video_total_frames}")
            print(f"Video Duration: {video_duration:.2f} seconds or {video_duration_minutes:.2f} minutes")

    except Exception as e:
        import traceback
        print(f"Unexpected error opening video file:")
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        print("\nFull traceback:")
        print(traceback.format_exc())
        return

def process_audio_in_chunks(audio_file_path, processor_function, chunk_length_ms=30000):
    """
    Process an audio file in chunks using the provided processor function.
    
    Parameters
    ----------
    audio_file_path : str
        Path to the audio file to process
    processor_function : function
        Function that takes a chunk path and processes it
    chunk_length_ms : int
        Length of each chunk in milliseconds (default: 30000 ms = 30 seconds)
        
    Returns
    -------
    list
        List of results from processing each chunk
    """
    # Load the audio file
    print("Loading audio file...")
    with VideoFileClip(audio_file_path) as video:
        audio = video.audio
        print(f"Audio duration: {audio.duration:.2f} seconds")
        
        # Calculate total chunks
        total_chunks = math.ceil(audio.duration * 1000 / chunk_length_ms)
        
        results = []
        print("\nProcessing audio...")
        with tqdm(total=total_chunks, desc="Processing") as pbar:
            for i in range(total_chunks):
                start_ms = i * chunk_length_ms / 1000  # Convert to seconds
                end_ms = min(start_ms + chunk_length_ms / 1000, audio.duration)
                chunk = audio.subclip(start_ms, end_ms)

                # Export the chunk to a temporary file
                temp_chunk_path = "temp_chunk.wav"
                chunk.write_audiofile(temp_chunk_path, verbose=False, logger=None)
                
                # Process the chunk
                result = processor_function(temp_chunk_path)
                results.append(result)
                
                # Update progress bar
                pbar.update(1)
                
        # Clean up temporary file
        if os.path.exists("temp_chunk.wav"):
            os.remove("temp_chunk.wav")
            
    return results 


def load_tsv_file(transcript_path):
    """
    Load and visualize language transcript data from the given .TSV file.

    Parameters
    ----------
    transcript_path : str
        Path to the .tsv transcript file.

    """

    # Load the .tsv into a pandas DataFrame
    transcript_df = pd.read_csv(transcript_path, sep='\t')

    # Select the first 20 rows (chunks)
    sample_transcript_data = transcript_df.iloc[:20]

    # Display the first 20 rows (chunks)
    # The first 11 rows are empty since no words were spoken during the
    # beginning of the episode.


def load_transcript(transcript_path):
    """
    Loads a transcript file and returns it as a DataFrame.

    Parameters
    ----------
    transcript_path : str
        Path to the .tsv transcript file.

    """
    df = pd.read_csv(transcript_path, sep='\t')
    return df


def get_movie_info(movie_path):
    """
    Extracts the frame rate (FPS) and total duration of a movie.

    Parameters
    ----------
    movie_path : str
        Path to the .mkv movie file.

    """
    with VideoFileClip(movie_path) as video:
        fps = video.fps
        duration = video.duration
    return fps, duration


def split_movie_into_chunks(movie_path, chunk_duration=1.49):
    """
    Divides a video into fixed-duration chunks.

    Parameters
    ----------
    movie_path : str
        Path to the .mkv movie file.
    chunk_duration : float, optional
        Duration of each chunk in seconds (default is 1.49).

    """
    fps, video_duration = get_movie_info(movie_path)
    chunks = []
    start_time = 0.0

    # Create chunks for the specified time
    while start_time < video_duration:
        end_time = min(start_time + chunk_duration, video_duration)
        chunks.append((start_time, end_time))
        start_time += chunk_duration
    return chunks

def extract_movie_segment_with_sound(movie_path, start_time, end_time,
    output_path='output_segment.mp4'):
    """
    Extracts a specific segment of a video with sound and saves it.

    Parameters
    ----------
    movie_path : str
        Path to the .mkv movie file.
    start_time : float
        Start time of the segment in seconds.
    end_time : float
        End time of the segment in seconds.
    output_path : str, optional
        Path to save the output segment (default is 'output_segment.mp4').

    """
    try:
        # Create movie segment
        with VideoFileClip(movie_path) as video:
            movie_segment = video.subclip(start_time, end_time)
            print(f"\nWriting movie file from {start_time}s until {end_time}s")
            
            # Write video file
            movie_segment.write_videofile(output_path, codec="libx264",
                audio_codec="aac", verbose=False, logger=None)
            
        return output_path
            
    except Exception as e:
        print(f"Error processing video: {str(e)}")
        return None


def explore_h5_file(file_path, selected_dataset):
    season_movie_dict = {}
    with h5py.File(file_path, 'r') as h5_file:
        for name, obj in h5_file.items():
            if isinstance(obj, h5py.Dataset):
                if selected_dataset == 'Friends':
                    season_movie = name.split('_')[1].split('-')[1][:3]  # Extract season (e.g., 's01')
                elif selected_dataset == 'Movie10':
                    season_movie = name.split('_')[1].split('-')[1][:-2]  # Extract movie (e.g., 'bourne')
                season_movie_dict.setdefault(season_movie, []).append(f"{name} (Shape: {obj.shape})")
    return season_movie_dict

# Function to display datasets in a DataFrame
def display_datasets_in_table(season_dict):
    max_len = max(len(v) for v in season_dict.values())
    df = pd.DataFrame({k: v + [''] * (max_len - len(v)) for k, v in sorted(season_dict.items())})
    print(df)


def load_transcript(transcript_path):
    """
    Loads a transcript file and returns it as a DataFrame.

    Parameters
    ----------
    transcript_path : str
        Path to the .tsv transcript file.

    """
    df = pd.read_csv(transcript_path, sep='\t')
    return df


def load_fmri(root_data_dir, subject):
    """
    Load the fMRI responses for the selected subject.

    Parameters
    ----------
    root_data_dir : str
        Root data directory.
    subject : int
        Subject used to train and validate the encoding model.

    Returns
    -------
    fmri : dict
        Dictionary containing the  fMRI responses.

    """

    fmri = {}

    ### Load the fMRI responses for Friends ###
    # Data directory
    fmri_file = f'sub-0{subject}_task-friends_space-MNI152NLin2009cAsym_atlas-Schaefer18_parcel-1000Par7Net_desc-s123456_bold.h5'
    fmri_dir = os.path.join(root_data_dir,
        'fmri', f'sub-0{subject}', 'func', fmri_file)
    # Load the the fMRI responses
    fmri_friends = h5py.File(fmri_dir, 'r')
    for key, val in fmri_friends.items():
        fmri[str(key[13:])] = val[:].astype(np.float32)
    del fmri_friends

    ### Load the fMRI responses for Movie10 ###
    # Data directory
    fmri_file = f'sub-0{subject}_task-movie10_space-MNI152NLin2009cAsym_atlas-Schaefer18_parcel-1000Par7Net_bold.h5'
    fmri_dir = os.path.join(root_data_dir,
        'fmri', f'sub-0{subject}', 'func', fmri_file)
    # Load the the fMRI responses
    fmri_movie10 = h5py.File(fmri_dir, 'r')
    for key, val in fmri_movie10.items():
        fmri[key[13:]] = val[:].astype(np.float32)
    del fmri_movie10
    # Average the fMRI responses across the two repeats for 'figures'
    keys_all = fmri.keys()
    figures_splits = 12
    for s in range(figures_splits):
        movie = 'figures' + format(s+1, '02')
        keys_movie = [rep for rep in keys_all if movie in rep]
        fmri[movie] = ((fmri[keys_movie[0]] + fmri[keys_movie[1]]) / 2).astype(np.float32)
        del fmri[keys_movie[0]]
        del fmri[keys_movie[1]]
    # Average the fMRI responses across the two repeats for 'life'
    keys_all = fmri.keys()
    life_splits = 5
    for s in range(life_splits):
        movie = 'life' + format(s+1, '02')
        keys_movie = [rep for rep in keys_all if movie in rep]
        fmri[movie] = ((fmri[keys_movie[0]] + fmri[keys_movie[1]]) / 2).astype(np.float32)
        del fmri[keys_movie[0]]
        del fmri[keys_movie[1]]

    ### Output ###
    return fmri
