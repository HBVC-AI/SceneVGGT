import open3d as o3d
import numpy as np
import os
import cv2
import argparse
import copy
from pathlib import Path
import tqdm

def depth_to_world(depth,intrinsic,extrinsic,dscale = 1000):
    h,w = depth.shape
    gx,gy = np.meshgrid(np.arange(w),np.arange(h))

    xyz = np.empty((h*w,3))
    gx = gx.flatten()
    gy = gy.flatten()
    
    fx,fy = intrinsic[0,0],intrinsic[1,1]
    cx,cy = intrinsic[0,2],intrinsic[1,2]

    depthi = depth[gy,gx].astype(np.int64)
    mask = np.logical_and(depthi != 65535,depthi != 0)
    depth = depth[gy,gx].astype(np.float64)/dscale


    xyz[:,0] = (gx-cx)*depth/fx
    xyz[:,1] = (gy-cy)*depth/fy
    xyz[:,2] = depth


    xyz = xyz[mask]

    pcd = xyz@(extrinsic.transpose()[:3,:3]) + extrinsic[:3,3]

    return pcd

def load_7scenes(path,n):
    gt_poses = []
    for i in range(n):
        frame_name = "frame-%06d.pose.txt" % i
        pose = np.loadtxt(os.path.join(path,frame_name))
        gt_poses.append(pose)
    gt_poses = np.array(gt_poses)
    return gt_poses


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    parser.add_argument('out')
    parser.add_argument('--limit', type=int, default=-1)
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument("--vis", action="store_true")

    args = parser.parse_args()
    
    n = sum(1 for _ in Path(args.path).glob("*pose.txt"))

    ids = np.arange(0,n,args.step,dtype=int)
    if args.limit != -1:
        ids = ids[:args.limit]

    dscale = 1000
    pcd_agg = np.empty((0,3))

    dsrate = 10

    gt_poses = load_7scenes(args.path,n)

    intrinsic = np.array([[585,0,320],[0,585,240],[0,0,1]])

    for i in tqdm.tqdm(ids):
        print(f"Reading frame: {os.path.join(args.path,'frame-%06d.depth.png'% i)}")
        depth_image = cv2.imread(os.path.join(args.path,"frame-%06d.depth.png" % i),-1)

        pcd = depth_to_world(depth_image,intrinsic,gt_poses[i],dscale)[::dsrate]

        pcd_agg = np.append(pcd_agg,pcd,0)

    

    pcd_gt = o3d.geometry.PointCloud()
    pcd_gt.points = o3d.utility.Vector3dVector(pcd_agg)
    print(pcd_agg.shape)
    o3d.io.write_point_cloud(args.out,pcd_gt)

    print(f"Saved to {args.out}")

    if args.vis == True:
        pcd_vis = copy.deepcopy(pcd_gt)
        pcd_vis.paint_uniform_color(np.array([1,0,0]))
        pcd_vis.estimate_normals()
        o3d.visualization.draw_geometries([pcd_vis])
