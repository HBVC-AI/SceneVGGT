import open3d as o3d
import numpy as np
import os
import cv2
import argparse
import copy
from pathlib import Path
import tqdm
from utils import accuracy, completion
import json

def load_npy(path):
	poses = np.load(path)
	if poses.shape[1] == 3:
		poses = np.insert(poses,3,[0,0,0,1],1)
	return poses

def load_7scenes(path,n):
    gt_poses = []
    for i in range(n):
        frame_name = "frame-%06d.pose.txt" % i
        pose = np.loadtxt(os.path.join(path,frame_name))
        gt_poses.append(pose)
    gt_poses = np.array(gt_poses)
    return gt_poses


def load_snpp(path, n):
	with open(path, 'r') as f:
		gt_json = json.load(f)
	gt_poses = []
	for i in range(n):
		frame_name = "frame_%06d" % i
		gt_poses.append(np.array(gt_json[frame_name]["aligned_pose"]))

	gt_poses = np.array(gt_poses)
	return gt_poses



if __name__ == "__main__":
    
    
    parser = argparse.ArgumentParser()
    parser.add_argument('est_pcd')
    parser.add_argument('gt_pcd')
    parser.add_argument('est_poses')
    parser.add_argument('gt_poses')
    parser.add_argument("--input", default="7scenes")
    parser.add_argument("--vis", action="store_true")

    args = parser.parse_args()
    
    est_pcd = o3d.io.read_point_cloud(args.est_pcd)
    gt_pcd = o3d.io.read_point_cloud(args.gt_pcd)

    est_poses = load_npy(args.est_poses)
    if args.input == "7scenes":
        gt_poses = load_7scenes(args.gt_poses,est_poses.shape[0])
        stop = o3d.pipelines.registration.ICPConvergenceCriteria()
    elif args.input == "snpp":
        gt_poses = load_snpp(args.gt_poses,est_poses.shape[0])
        stop = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
    
    #est to gt
    Tg = gt_poses[0]
    Te = est_poses[0]

    Tei = np.eye(4)
    Tei[:3,:3] = np.linalg.inv(Te[:3,:3])
    Tei[:3,3] = Tei[:3,:3]@Te[:3,3]*-1

    Te2g = Tg@Tei

    reg = Tadjust = o3d.pipelines.registration.registration_icp(
        est_pcd,
        gt_pcd,
        max_correspondence_distance=0.1,
        init=Te2g,
        estimation_method =o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria = stop
    )

    Te2gf = reg.transformation

    est_pcd.transform(Te2gf)

    est_pcd.estimate_normals()
    gt_pcd.estimate_normals()

    gt_normal = np.asarray(gt_pcd.normals)
    est_normal = np.asarray(est_pcd.normals)

    acc, acc_med, nc1, nc1_med = accuracy(
        gt_pcd.points, est_pcd.points, gt_normal, est_normal
    )
    comp, comp_med, nc2, nc2_med = completion(
        gt_pcd.points, est_pcd.points, gt_normal, est_normal
    )

    print(f"Acc: {acc}, Acc (med): {acc_med}, Comp: {comp}, Comp (med): {comp_med}")
    print(f"NC1: {nc1}, NC1 (med): {nc1_med}, NC2: {nc2}, NC2 (med): {nc2_med}")
    chamfer = (acc+comp)/2
    print(f"Chamfer: {chamfer}")
    ncall = (nc1+nc2)/2
    ncall_med = (nc1_med+nc2_med)/2
    print(f"NC: {ncall}, NC med: {ncall_med}")
    
    if args.vis == True:
        est_pcd.paint_uniform_color([0,0,1])
        gt_pcd.paint_uniform_color([1,0,0])
        o3d.visualization.draw_geometries([est_pcd,gt_pcd])
