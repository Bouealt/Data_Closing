from sklearn.manifold import TSNE
import pandas as pd
import plotly.express as px
import os
import shutil

# a function to group connected components
def get_clusters(df, sort_by='count', min_count=2, ascending=False):
    
    if 'filename' not in df.columns:
        print("Warning: 'filename' column not found in the dataframe.")
        return None
    
    # columns to aggregate
    agg_dict = {'filename': list, 'mean_distance': max, 'count': len}

    if 'label' in df.columns:
        agg_dict['label'] = list

    # filter by count
    df = df[df['count'] >= min_count]

    # group and aggregate columns
    grouped_df = df.groupby('component_id').agg(agg_dict)

    # sort
    grouped_df = grouped_df.sort_values(by=[sort_by], ascending=ascending)
    return grouped_df


def vis_cluster_tsne(X, y, filenames, output):
    # Instantiate and fit TSNE model
    tsne = TSNE(n_components=3, verbose=1, perplexity=40, n_iter=300)
    tsne_result = tsne.fit_transform(X)

    # Create a pandas dataframe with the embeddings and labels
    df = pd.DataFrame({'tsne_1': tsne_result[:, 0],
                       'tsne_2': tsne_result[:, 1],
                       'tsne_3': tsne_result[:, 2],
                       'component': y,
                       'filename': filenames})

    # Create a Plotly 3D scatter plot with colored points
    fig = px.scatter_3d(df, x='tsne_1', y='tsne_2', z='tsne_3',
                        color='component',
                        opacity=0.5,
                        hover_data=['component', 'filename'])
    # Save the figure to an image file (e.g., 'plot.png')
    fig.write_image(os.path.join(output, 'vis', 'cluster.png'))

############################################################################
# IO process
def safe_mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def getlist(dir, extension):
    """get a list of all files based on the specified file suffix name, like .jpg/.pts etc.
    :param dir:
        root diectory path.
    :param extension:
        specified file suffix name, like .jpg/.pts etc.
    :return:
        files list.
    """
    files_list = []
    files_name = []
    if not isinstance(dir, list):
        dir = [dir]
    if isinstance(extension, str):
        extension = [extension]

    for dir_item in dir:
        print(dir_item)
        for root, dirs, files in os.walk(dir_item, topdown=False):
            for name in dirs:
                # print(os.path.join(root, name))
                pass
            for name in files:
                filename, ext = os.path.splitext(name)
                if ext in extension:
                    files_list.append(os.path.join(root, name))
                    files_name.append(name)
    return files_list, files_name

def group_batch(images_path, group_len=900000, ext=['.jpg', '.png', '.jpeg']):
    assert os.path.exists(images_path)
    imgs_list, imgs_names = getlist(images_path, ext)
    imgs_list, imgs_names = imgs_list, imgs_names
    
    total_len = len(imgs_list)
    part_num = total_len//group_len
    if total_len % group_len == 0:
        indices = [group_len] * (total_len//group_len)
    else:
        indices = [group_len] * (total_len//group_len + 1)
        indices[-1] = total_len - part_num * group_len
        
    print(f"=> Fastdup, total load {total_len} images, split {indices} part.")
    grouped_images = []
    idx = 0
    for jdx in indices:
        grouped_images.append(imgs_list[idx: idx + jdx])
        idx = idx + jdx

    return grouped_images

def safe_mkdir_rm(path):
    if not os.path.exists(path):
        os.makedirs(path)
    else:
        shutil.rmtree(path)
        
def safe_rmdir(path):
    if os.path.exists(path):
        shutil.rmtree(path)

def get_values_by_keys(dictionary, keys):
    return [dictionary[key] for key in keys if key in dictionary]