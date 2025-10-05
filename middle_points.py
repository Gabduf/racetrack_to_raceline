from scipy.interpolate import interp1d
from scipy.spatial import cKDTree
from image_to_track_edges import ImageToTrackEdges
import os
os.environ['QT_QPA_PLATFORM'] = 'xcb'
import cv2
import numpy as np
import matplotlib.pyplot as plt

def generate_raceline(inner_edge, outer_edge, num_points=500, plot=True):
    """
    Generate a raceline / centerline from inner and outer track edges.
    
    Parameters:
        inner_edge (np.ndarray): (N,2) array of inner edge coordinates
        outer_edge (np.ndarray): (M,2) array of outer edge coordinates
        num_points (int): number of points to resample along the edges
        plot (bool): whether to plot the edges and raceline
    
    Returns:
        centerline (np.ndarray): (num_points,2) array of raceline points
    """
    
    def resample_contour(contour, num_points):
        """
        Resample a contour to have exactly num_points, equally spaced along its length.
        """
        # Close the contour if not already closed
        if not np.allclose(contour[0], contour[-1]):
            contour = np.vstack([contour, contour[0]])
        
        # STEP 1: Compute distances between consecutive points
        dists = np.sqrt(np.sum(np.diff(contour, axis=0)**2, axis=1))
        cumulative = np.insert(np.cumsum(dists), 0, 0)
        total_length = cumulative[-1]
        
        # STEP 2: Normalize to 0-1 range
        t = cumulative / total_length
        
        # STEP 3: Interpolate with cubic for smoother results
        fx = interp1d(t, contour[:,0], kind='cubic')
        fy = interp1d(t, contour[:,1], kind='cubic')
        
        # STEP 4: Sample at equally-spaced parametric values
        t_new = np.linspace(0, 1, num_points, endpoint=False)
        new_contour = np.stack([fx(t_new), fy(t_new)], axis=1)
        
        return new_contour
    
    # -------------------------
    # STEP 1: Resample inner edge uniformly
    # -------------------------
    inner_resampled = resample_contour(inner_edge, num_points)
    
    # -------------------------
    # STEP 2: For each inner point, find closest outer point
    # This creates proper correspondence across the track
    # -------------------------
    # Build a KD-tree for fast nearest neighbor search
    outer_tree = cKDTree(outer_edge)
    
    # For each point on inner edge, find the nearest point on outer edge
    distances, indices = outer_tree.query(inner_resampled)
    outer_corresponding = outer_edge[indices]
    
    # -------------------------
    # STEP 3: Compute centerline as midpoint
    # Now the points actually correspond properly
    # -------------------------
    centerline = (inner_resampled + outer_corresponding) / 2
    
    # -------------------------
    # STEP 4: Smooth the centerline to remove jitter
    # -------------------------
    centerline_smooth = resample_contour(centerline, num_points)
    
    # -------------------------
    # STEP 5: Optional visualization
    # -------------------------
    if plot:
        plt.figure(figsize=(12,8))
        plt.plot(outer_edge[:,0], outer_edge[:,1], 'r-', label='Outer Edge', linewidth=2, alpha=0.6)
        plt.plot(inner_edge[:,0], inner_edge[:,1], 'b-', label='Inner Edge', linewidth=2, alpha=0.6)
        plt.plot(centerline_smooth[:,0], centerline_smooth[:,1], 'g-', label='Raceline', linewidth=3)
        
        # Show some correspondence lines
        for i in range(0, num_points, num_points//20):
            plt.plot([inner_resampled[i,0], outer_corresponding[i,0]], 
                    [inner_resampled[i,1], outer_corresponding[i,1]], 
                    'k--', alpha=0.2, linewidth=0.5)
        
        plt.gca().invert_yaxis()
        plt.axis('equal')
        plt.legend()
        plt.title('Race Track with Generated Centerline')
        plt.tight_layout()
        plt.show()
    
    return centerline_smooth

def save_raceline_to_file(raceline, filename="raceline.txt"):
    """
    Save the raceline points to a file in [x, y] format.

    Parameters:
        raceline (np.ndarray): (N,2) array of raceline points
        filename (str): output file name
    """
    with open(filename, 'w') as f:
        for point in raceline:
            f.write(f"[{point[0]:.6f}, {point[1]:.6f}]\n")
    print(f"Raceline saved to {filename}")


if __name__ == "__main__":
    image_path = 'Spielberg_map.png'
    img_to_track = ImageToTrackEdges(image_path)
    outer_edge, inner_edge = img_to_track.get_track_edges()
    
    print(f"Inner edge: {inner_edge.shape}")
    print(f"Outer edge: {outer_edge.shape}")
    
    raceline = generate_raceline(inner_edge, outer_edge, num_points=500, plot=True)
    print(f"Generated raceline with {len(raceline)} points")
    save_raceline_to_file(raceline, filename="raceline.csv")