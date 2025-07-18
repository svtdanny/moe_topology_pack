# How to generate activations dataset

### Generate

```
cd get_deepseek_stats
python3 collect_expert_stats_deepseek.py
mkdir 16b_200
mv *.json 16b_200/
mv *.pt 16b_200/
```

### Scale (Optional)

If you want to simulate custom number of layers or expers per layers,
then you can scale existing ones with patterns from source stats

```
python3 scale_stats.py
```

### Split

__to be done__

# How to evaluate

For configuration, see __configs/default.yaml__

To run config for program

```
python3 evaluator.py 
--config_path configs/default.yaml 
--program_path programs/lpopt_load_aware.py 
```

### Use activations data

Note, for statistics based algorithms, use `train_per_layer_stats_path` field in `.yaml` config.  
If you don't need to pass it, just comment line in config. 
