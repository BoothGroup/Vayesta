import vayesta

# Set up Vayesta's output explicitly, such that the default setup does not take pytest's command line options (e.g.
# -q or -v) as Vayesta's deprecated command line options.
vayesta.setup()
