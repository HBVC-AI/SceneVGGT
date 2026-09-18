import open3d as o3d
import numpy as np
from evo.core.trajectory import PosePath3D
from evo.core.metrics import PoseRelation
import evo.main_ape as main_ape
import json
import os
import cv2
import argparse
from pathlib import Path

def load_npy(path):
	poses = np.load(path)
	if poses.shape[1] == 3:
		poses = np.insert(poses,3,[0,0,0,1],1)
	return poses

def load_snpp(path, limit, step):
	with open(path, 'r') as f:
		gt_json = json.load(f)
	gt_poses = []
	n = len(gt_json)
	ids = np.arange(0,n,step,dtype=int)
	if limit != -1:
		ids = ids[:limit]
	for i in ids:
		frame_name = "frame_%06d" % i
		gt_poses.append(np.array(gt_json[frame_name]["pose"]))

	gt_poses = np.array(gt_poses)
	return gt_poses

def load_7scenes(path, limit, step):
	gt_poses = []
	n = sum(1 for _ in Path(path).glob("*pose.txt"))
	ids = np.arange(0,n,step,dtype=int)
	if limit != -1:
		ids = ids[:limit]
	for i in ids:
		frame_name = "frame-%06d.pose.txt" % i
		pose = np.loadtxt(os.path.join(path,frame_name))
		gt_poses.append(pose)
	gt_poses = np.array(gt_poses)
	return gt_poses

if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument('estpath') #needs to be c2w
	parser.add_argument('gtpath')
	parser.add_argument("--step", type=int, default=1)
	parser.add_argument("--limit", type=int, default=-1)
	parser.add_argument("--input", default="7scenes")

	args = parser.parse_args()

	step=args.step
	limit=args.limit

	est_poses = load_npy(args.estpath)
	if args.input == "snpp":
		gt_poses = load_snpp(args.gtpath,limit,step)
	elif args.input == "7scenes":
		gt_poses = load_7scenes(args.gtpath,limit,step)

	if gt_poses.shape[0] != est_poses.shape[0]:
		print(f"INCORRECT POSES LENGTHS! gt: {gt_poses.shape[0]} est:{est_poses.shape[0]}")
		
	else:
		ate_result = main_ape.ape(PosePath3D(poses_se3=gt_poses),PosePath3D(poses_se3=est_poses),pose_relation=PoseRelation.translation_part,align=True,correct_scale=True)
		print(ate_result)
