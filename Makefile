.PHONY: all qwen inkling tests clean

all: qwen inkling

qwen:
	$(MAKE) -C qwen -j$$(nproc)

inkling:
	$(MAKE) -C inkling -j$$(nproc)

tests:
	$(MAKE) -C inkling tests

clean:
	$(MAKE) -C qwen clean
	$(MAKE) -C inkling clean
