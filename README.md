# Apices


## Code
:herb: **The code of IoU attack for SiamRPN++ is released!!**
- You should put the datasets into ```pysot/testing_dataset``` folder.
- Please download the pretrained model and set the environments of SiamPRN++.
- See [SiamRPN++](https://github.com/STVIR/pysot) for more details.

Test the original performance on OTB100 dataset, please use the following command.
```
cd pysot/experiments/siamrpn_r50_l234_dwxcorr
python -u ../../tools/test_original.py 	\
	--snapshot model.pth 	\ # model path
	--dataset OTB100 	\ # dataset name
	--config config.yaml	  # config file
```
Test IoU attack on VOT2018 dataset, please use the following command.
```
cd pysot/experiments/siamrpn_r50_l234_dwxcorr
python -u ../../tools/test_IoU_attack.py 	\
	--snapshot model.pth 	\ # model path
	--dataset VOT2018 	\ # dataset name
	--config config.yaml	  # config file
```

For the adversarial attack of other datasets, you should change the dataset name as mentioned above.


Thank you :)

## Reference
We choose three representative trackers, SiamRPN++, IoUAttack. 
The original code of these trackers are list as follows:
- SiamRPN++: https://github.com/STVIR/pysot
-IoUAttack: https://github.com/VISION-SJTU/IoUattack

Thanks for their wonderful works!

## License
Licensed under an MIT license.
