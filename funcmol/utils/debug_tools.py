import umap
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

def plot_codes_umap(data_codes, sample_codes, traj=None, times=None, filename=None):
    umap_model = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, metric="euclidean", random_state=42)
    codes_2d = umap_model.fit_transform(data_codes)

    samples_2d = umap_model.transform(sample_codes)

    if traj:
        traj_2d = [umap_model.transform(x_k.numpy()) for x_k in traj]
    
    if times:
        times_np = np.array(times)
        norm = mpl.colors.Normalize(vmin=times_np.min(), vmax=times_np.max())
        cmap = plt.cm.viridis

    fig, ax = plt.subplots(figsize=(8,8))
    ax.scatter(
        codes_2d[:,0],
        codes_2d[:,1],
        s=20,
        alpha=0.6,
        label="Data Codes"
    )

    ax.scatter(
        samples_2d[:, 0],
        samples_2d[:, 1],
        s=80,
        marker="x",
        linewidths=2,
        label="Sampled Codes"
    )

    if traj:
        # for i in range(len(times)):
        #     full_traj = np.stack([traj_2d[k][i] for k in range(len(traj_2d))])
        #     plt.plot(
        #         full_traj[:,0],
        #         full_traj[:,1],
        #         marker="o",
        #         linewidth=2,
        #         alpha=0.8,
        #         c=[times[i]] * full_traj.shape[0],
        #         cmap=cmap,
        #         norm=norm
        #     )

        for k, t in enumerate(times_np):
            pts = traj_2d[k]

            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=50,
                alpha=0.9,
                c=[t] * pts.shape[0],
                cmap=cmap,
                norm=norm,
            )

        for i in range(128):
            traj = np.stack([traj_2d[k][i] for k in range(len(traj_2d))])
            ax.plot(
                traj[:, 0],
                traj[:, 1],
                color="black",
                alpha=0.15,
                linewidth=1,
            )

        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])

        cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Time t")


    ax.legend()
    ax.set_title("UMAP of Latent Space: Data vs Samples")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    fig.tight_layout()
    if filename:
        plt.savefig(filename)
    else:
        plt.savefig("UMAP_Samples.png")

def plot_loss_over_sample(loss_per_t, t_vals, epoch, loss_type="interpol"):
    fig, ax = plt.subplots()
    plt.plot(t_vals, loss_per_t)
    plt.xlabel("t")
    plt.ylabel("Loss")
    plt.savefig(f"{loss_type}_e{epoch}_sampling_loss.png")